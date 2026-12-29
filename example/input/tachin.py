"""Tachin (途见科技) Pro-E EMF glove input device.

Data pipeline:
    glove (serial) -> Tachin service (HTTP, 127.0.0.1:5000, SSE)
                   -> raw 5 fingertip poses (position + quaternion)
                   -> QnBot SDK C++ replay bridge -> 25-node wrist-local skeleton
                   -> 21 MediaPipe-order landmarks, wrist-relative, metres

The service only streams the raw fingertip poses; the 25-node skeleton is
reconstructed locally by the vendor's ``libqnbot_hand.so`` through a small
C++ bridge (compiled on startup with ``g++``).  The returned landmarks follow
the same convention as the other input devices: wrist at the origin, metres,
MediaPipe 21-point order.  ``Retargeter`` estimates the wrist frame itself.

Usage:
    python teleop_sim.py --input tachin --robot sharpa --hand right \\
        --tachin-serial-port /dev/ttyACM0
    python teleop_sim.py --input tachin --robot sharpa --hand right   # existing session
"""

from __future__ import annotations

import atexit
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Optional

import numpy as np

_TACHIN_DIR = Path(__file__).parent / "third_party" / "tachin"
if str(_TACHIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TACHIN_DIR))

from emf_reader import (  # noqa: E402
    DEFAULT_URL,
    EmfFrame,
    close_session,
    iter_emf_frames,
    open_serial_session,
)

logger = logging.getLogger(__name__)

DEFAULT_DEVICE_SET = "0"
DEFAULT_TIMEOUT_S = 10.0

# Node order reported by the QnBot SDK bridge (25 wrist-local nodes).
SKELETON_NAMES = (
    "wrist",
    "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip",
    "index_metacarpal", "index_proximal", "index_intermediate", "index_distal", "index_tip",
    "middle_metacarpal", "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
    "ring_metacarpal", "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
    "little_metacarpal", "little_proximal", "little_intermediate", "little_distal", "little_tip",
)

# MediaPipe 21-point order selected from the 25-node skeleton.  The four
# non-thumb metacarpal nodes are dropped; the thumb keeps its metacarpal as
# MP[1] (CMC), proximal as MP[2] (MCP), distal as MP[3] (IP) and tip as MP[4].
MP_SKELETON_NAMES = (
    "wrist",
    "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip",
    "index_proximal", "index_intermediate", "index_distal", "index_tip",
    "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
    "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
    "little_proximal", "little_intermediate", "little_distal", "little_tip",
)
MP_SKELETON_INDICES = tuple(SKELETON_NAMES.index(name) for name in MP_SKELETON_NAMES)


def quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"expected a finite quaternion (x, y, z, w), got {quaternion!r}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-9:
        raise ValueError("quaternion must be non-zero")
    x, y, z, w = q / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def skeleton_to_landmarks(points: np.ndarray) -> np.ndarray:
    """Convert a 25-node wrist-local skeleton to 21 MediaPipe landmarks.

    Args:
        points: (25, 3) skeleton positions in metres, ordered as
            ``SKELETON_NAMES``.

    Returns:
        (21, 3) float32 landmarks in metres, wrist at the origin.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (len(SKELETON_NAMES), 3):
        raise ValueError(
            f"expected a ({len(SKELETON_NAMES)}, 3) skeleton, got {points.shape}"
        )
    if not np.all(np.isfinite(points)):
        raise ValueError("skeleton contains non-finite positions")
    landmarks = points[list(MP_SKELETON_INDICES)]
    landmarks = landmarks - landmarks[0:1]
    return landmarks.astype(np.float32)


def resolve_sdk_root(explicit: Optional[str] = None) -> Path:
    """Return the QnBot SDK ``builtin`` directory containing include/lib."""

    def _valid(path: Path) -> bool:
        return (
            (path / "include" / "qnbot_hand" / "qnbot_hand.hpp").is_file()
            and (path / "lib" / "libqnbot_hand.so").is_file()
        )

    if explicit:
        root = Path(explicit).expanduser()
        if not _valid(root):
            raise FileNotFoundError(
                f"QnBot SDK root is missing include/qnbot_hand/qnbot_hand.hpp or "
                f"lib/libqnbot_hand.so: {root}"
            )
        return root.resolve()

    candidates = []
    for lib in (Path.home() / ".tachin-q").glob("*/builtin/lib/libqnbot_hand.so"):
        candidate = lib.parents[1]
        if _valid(candidate):
            candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError(
            "QnBot SDK not found under ~/.tachin-q/*/builtin; install the Tachin "
            "client and connect the glove once, or pass --tachin-sdk-root"
        )
    if len(candidates) > 1:
        candidates.sort(key=lambda path: (path / "lib" / "libqnbot_hand.so").stat().st_mtime)
        logger.info(
            "Multiple QnBot SDK roots found; using the most recent: %s",
            candidates[-1],
        )
    return candidates[-1].resolve()


def resolve_calibration(sdk_root: Path, explicit: Optional[str] = None) -> Path:
    """Return the hand calibration YAML used by the QnBot SDK.

    Prefers the newest glove calibration the Tachin service saved under
    ``~/.qnbot/glove/calibrations/*/artifacts/hand_system.yaml``; falls back to
    the SDK's generic ``dynamic_openxr_hand_system.yaml`` when none exists.
    """
    if explicit:
        path = Path(explicit).expanduser()
    else:
        saved = sorted(
            (Path.home() / ".qnbot" / "glove" / "calibrations").glob(
                "*/artifacts/hand_system.yaml"
            ),
            key=lambda p: p.stat().st_mtime,
        )
        if saved:
            return saved[-1].resolve()
        path = (
            sdk_root / "share" / "qnbot_hand" / "hands"
            / "dynamic_openxr_hand" / "dynamic_openxr_hand_system.yaml"
        )
    if not path.is_file():
        raise FileNotFoundError(f"QnBot calibration YAML not found: {path}")
    return path.resolve()


def _prepare_calibration(path: Path, sdk_root: Path, scratch: Path) -> Path:
    """Make a save calibration artifact usable when its resource root is stale.

    Calibration files saved by the client can pin ``__resource_root__`` to the
    machine that produced them (``/home/user/...``).  Rewrite that key into a
    scratch copy so the SDK can find its meshes/URDF on this machine.
    """
    text = path.read_text(encoding="utf-8")
    if "__resource_root__" not in text:
        return path
    resource_root = sdk_root / "share" / "qnbot_hand"
    if str(resource_root) in text:
        return path
    lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith("__resource_root__:"):
            line = f"__resource_root__: {resource_root}\n"
        lines.append(line)
    rewritten = scratch / "hand_system.yaml"
    rewritten.write_text("".join(lines), encoding="utf-8")
    return rewritten


def compile_sdk_bridge(sdk_root: Path, output: Path) -> Path:
    """Compile the QnBot SDK replay bridge into ``output``."""
    source = _TACHIN_DIR / "qnbot_skeleton_replay.cpp"
    if not source.is_file():
        raise FileNotFoundError(f"QnBot bridge source not found: {source}")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ is required to build the Tachin QnBot SDK bridge")
    command = [
        compiler, "-std=c++17", "-O2", f"-I{sdk_root / 'include'}",
        str(source), f"-L{sdk_root / 'lib'}",
        f"-Wl,-rpath,{sdk_root / 'lib'}", "-lqnbot_hand", "-o", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "failed to compile the Tachin QnBot SDK bridge:\n"
            + (result.stderr or result.stdout).strip()
        )
    return output


class _SdkBridge:
    """One QnBot SDK engine process fed with raw EMF fingertip poses."""

    def __init__(self, executable: Path, calibration: Path, side: str) -> None:
        self._side = side
        self._process = subprocess.Popen(
            [str(executable), str(calibration), side],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        )
        header = self._process.stdout.readline().decode().strip().split()
        if not header or header[0] != "NODES" or len(header[1:]) != len(SKELETON_NAMES):
            self.close()
            raise RuntimeError(
                "QnBot SDK did not provide the 25 skeleton nodes"
                f" (got {len(header) - 1 if header else 0})"
            )
        names = header[1:]
        try:
            self._order = [names.index(name) for name in SKELETON_NAMES]
        except ValueError as exc:
            self.close()
            raise RuntimeError(f"QnBot SDK skeleton scheme mismatch: {exc}") from exc
        self._last_timestamp_ms: Optional[float] = None
        self._relative_time_s = 0.0

    def step(self, frame: EmfFrame) -> np.ndarray:
        """Run the SDK on one raw EMF frame and return (25, 3) wrist-local points."""
        if not all(tip.valid for tip in frame.fingertips):
            raise ValueError("QnBot SDK requires all five fingertip poses")
        if self._last_timestamp_ms is not None:
            delta = (frame.received_timestamp_ms - self._last_timestamp_ms) / 1000.0
            # Keep the SDK clock on wall time.  Capping at 1/120 s made the
            # skeleton run in slow motion whenever the reader fell below
            # 120 Hz (e.g. GIL contention with the solver thread).
            self._relative_time_s += float(np.clip(delta, 1.0 / 260.0, 0.1))
        self._last_timestamp_ms = frame.received_timestamp_ms

        positions = np.asarray(
            [tip.position_m for tip in frame.fingertips], dtype=np.float64
        )
        rotations = np.stack([
            quaternion_xyzw_to_matrix(tip.quaternion_xyzw)
            for tip in frame.fingertips
        ])
        mask = 0
        for index, tip in enumerate(frame.fingertips):
            if tip.valid:
                mask |= 1 << index
        values = np.concatenate((positions, rotations.reshape(5, 9)), axis=1).ravel()
        line = f"{self._relative_time_s:.10f} {mask} " + " ".join(map(str, values)) + "\n"
        try:
            self._process.stdin.write(line.encode())
            self._process.stdin.flush()
            reply = self._process.stdout.readline().decode().strip().split()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"QnBot SDK bridge pipe failed: {exc}") from exc
        if not reply or reply[0] != "POSE" or len(reply) != 1 + len(SKELETON_NAMES) * 3:
            return_code = self._process.poll()
            detail = f" (exit code {return_code})" if return_code is not None else ""
            raise RuntimeError(f"QnBot SDK did not return POSE{detail}")
        points = np.asarray(reply[1:], dtype=np.float64).reshape(
            len(SKELETON_NAMES), 3
        )[self._order]
        if not np.all(np.isfinite(points)):
            raise RuntimeError("QnBot SDK returned a non-finite skeleton")
        return points

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass


class TachinInput:
    """Tachin (途见科技) Pro-E EMF glove input device.

    Args:
        hand_side: ``"left"`` or ``"right"``; selects the glove side and the
            retargeting side.
        base_url: Tachin service base URL.
        device_set: Device pack id used when subscribing to an existing session.
        serial_port: Glove data serial port (e.g. ``/dev/ttyACM0``).  When set,
            the service is configured for Pro-E EMF and a session is opened and
            released on exit.  When omitted, subscribes to an existing session.
        sn: Optional glove firmware serial number, used as a retry fallback
            when the explicit serial port cannot be opened.
        sdk_root: QnBot SDK ``builtin`` directory; auto-detected from
            ``~/.tachin-q/*/builtin`` when omitted.
        calibration: QnBot ``hand_system.yaml``; defaults to the SDK's
            ``dynamic_openxr_hand_system.yaml``.
        timeout: Seconds without a raw EMF frame before the stream fails.
        attempts: Serial session creation attempts before giving up.
    """

    def __init__(
        self,
        hand_side: str = "right",
        base_url: str = DEFAULT_URL,
        device_set: str = DEFAULT_DEVICE_SET,
        serial_port: Optional[str] = None,
        sn: str = "",
        sdk_root: Optional[str] = None,
        calibration: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        attempts: int = 5,
    ) -> None:
        self._side = hand_side.lower()
        if self._side not in ("left", "right"):
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")
        if sn and not serial_port:
            raise ValueError("--tachin-sn requires --tachin-serial-port")
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"timeout must be positive and finite, got {timeout!r}")
        if attempts < 1:
            raise ValueError(f"attempts must be positive, got {attempts!r}")

        self._base_url = base_url
        self._timeout = float(timeout)
        self._lock = threading.Lock()
        self._hands = {
            "left": np.zeros((21, 3), dtype=np.float32),
            "right": np.zeros((21, 3), dtype=np.float32),
        }
        self._has_data = False
        self._finished = False
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._closed = False
        self._owned_session: Optional[str] = None
        self._stream = None
        self._thread: Optional[threading.Thread] = None
        self._bridge: Optional[_SdkBridge] = None
        self._scratch: Optional[tempfile.TemporaryDirectory] = None

        try:
            self._sdk_root = resolve_sdk_root(sdk_root)
            self._scratch = tempfile.TemporaryDirectory(prefix="anydex-tachin-")
            scratch_path = Path(self._scratch.name)
            calibration_path = resolve_calibration(self._sdk_root, calibration)
            calibration_path = _prepare_calibration(
                calibration_path, self._sdk_root, scratch_path
            )
            bridge_path = compile_sdk_bridge(
                self._sdk_root, scratch_path / "qnbot_skeleton_replay"
            )
            self._bridge = _SdkBridge(bridge_path, calibration_path, self._side)

            if serial_port:
                self._owned_session = open_serial_session(
                    self._base_url, device_set, self._side, serial_port, sn,
                    attempts=attempts,
                )
            self._device_set = self._owned_session or device_set
        except Exception:
            self.stop()
            raise

        atexit.register(self.stop)
        self._thread = threading.Thread(
            target=self._reader_loop, name=f"tachin-emf-{self._side}", daemon=True
        )
        self._thread.start()

        logger.info(
            "TachinInput started — %s glove, service %s, device set %s, SDK %s",
            self._side, self._base_url, self._device_set, self._sdk_root,
        )
        print(
            f"[TachinInput] {self._side} glove via {self._base_url} "
            f"(device set {self._device_set}, SDK {self._sdk_root})",
            flush=True,
        )

    # ── public interface ────────────────────────────────────────────────────

    def get_fingers_data(self) -> dict:
        """Return both hand landmarks in MediaPipe (21, 3) format (metres)."""
        with self._lock:
            return {
                "left_fingers": self._hands["left"].copy(),
                "right_fingers": self._hands["right"].copy(),
            }

    def stop(self) -> None:
        """Stop streaming, terminate the bridge and release an owned session."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        stream = self._stream
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._cleanup()

    # ── internal streaming ──────────────────────────────────────────────────

    def _reader_loop(self) -> None:
        try:
            stream = iter_emf_frames(
                self._side, self._device_set, self._base_url, timeout=self._timeout
            )
            self._stream = stream
            with closing(stream):
                for frame in stream:
                    if self._stop.is_set():
                        return
                    # The QnBot SDK rejects frames missing any configured fingertip.
                    if not all(tip.valid for tip in frame.fingertips):
                        continue
                    skeleton = self._bridge.step(frame)
                    landmarks = skeleton_to_landmarks(skeleton)
                    with self._lock:
                        self._hands[self._side] = landmarks
                        self._has_data = True
        except Exception as exc:
            if self._stop.is_set():
                return
            self._error = exc
            self._finished = True
            logger.error("Tachin input stopped: %s", exc)
            print(f"[TachinInput] stopped: {exc}", file=sys.stderr, flush=True)

    def _cleanup(self) -> None:
        bridge = self._bridge
        self._bridge = None
        if bridge is not None:
            try:
                bridge.close()
            except Exception:
                pass
        session = self._owned_session
        self._owned_session = None
        if session is not None:
            try:
                close_session(self._base_url, session)
            except Exception as exc:
                logger.warning("Could not release Tachin session %s: %s", session, exc)
        scratch = self._scratch
        self._scratch = None
        if scratch is not None:
            try:
                scratch.cleanup()
            except Exception:
                pass
