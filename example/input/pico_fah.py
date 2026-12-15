"""PICO left-camera hand tracking (FAH-S) from the FAH repo.

Like ``pico_umetrack`` this input streams the headset cameras to the PC and
runs a hand model there, but the model is FAH-S on the left image only:
``FAH/pico_camera_tool/pico-camera live`` writes one JSON record per processed
frame to ``<session>/predictions.jsonl`` (line-buffered), and this module
tails that file.

Two operating modes:

  live (default):
    Starts ``pico-camera live`` as a child process with ``--output`` pointing
    at a fresh session directory, using the FAH Python environment (torch /
    CUDA live there, not in this one).  The headset camera is stopped when
    this process exits.

  replay (``--file path/to/predictions.jsonl``):
    Replays a recorded session, paced by the capture timestamps.

Each record lists ``hands`` with ``is_right``, ``score`` and ``joints3d``:
21 points in MediaPipe order (wrist, thumb 1-4, index 1-4, middle 1-4,
ring 1-4, pinky 1-4; MANO joint definition), in the left camera's OpenCV
frame (x right, y down, z forward) and metres - the same frame as
``pico_umetrack``.  The best-scoring hand per side is made wrist-relative;
the Retargeter estimates the wrist frame itself.

Configs live in ``config/<optimizer>/pico_fah/`` (initialised from pico_umetrack).

Usage:
    python teleop_sim.py --input pico_fah --robot sharpa --hand right
    python teleop_sim.py --input pico_fah --file /path/to/predictions.jsonl --robot sharpa
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FAH_ROOT = str(Path.home() / "yisheng" / "FAH")
DEFAULT_FAH_PYTHON = str(Path.home() / "anaconda3" / "envs" / "fah" / "bin" / "python")
LAUNCHER = "pico_camera_tool/pico-camera"
DEFAULT_DURATION_S = 600
MAX_DURATION_S = 3600  # pico-camera live limit

_POLL_S = 0.005
_STOP_GRACE_S = 20.0  # live cleanup stops the headset camera and restores gestures


def _parse_hand(hand: dict) -> Optional[np.ndarray]:
    try:
        result = np.asarray(hand["joints3d"], dtype=np.float32).reshape(21, 3)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(result)):
        return None
    result -= result[0].copy()
    return result


def _parse_record(line: str) -> Optional[dict]:
    """Return ``{"t": seconds, "left": ..., "right": ...}`` or None."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict):
        return None
    best: dict[str, tuple[float, np.ndarray]] = {}
    hands = record.get("hands")
    for hand in hands if isinstance(hands, list) else []:
        if not isinstance(hand, dict):
            continue
        points = _parse_hand(hand)
        if points is None:
            continue
        side = "right" if hand.get("is_right") else "left"
        score = float(hand.get("score") or 0.0)
        if side not in best or score > best[side][0]:
            best[side] = (score, points)
    timestamp_ns = record.get("capture_timestamp_ns")
    return {
        "t": float(timestamp_ns) * 1e-9 if isinstance(timestamp_ns, (int, float)) else None,
        "left": best["left"][1] if "left" in best else None,
        "right": best["right"][1] if "right" in best else None,
    }


class PicoFah:
    """PICO left-camera FAH-S hand tracking input device.

    Args:
        fah_root: Path to the ``FAH`` repository (live mode).
        python: Python interpreter of the FAH environment (live mode).
        duration: Session duration in seconds passed to ``pico-camera live``.
        headless: Run without the FAH preview window (live mode).
        backbone: FAH model, ``s`` (real time) or ``l`` (more GPU memory, slower).
        keep_gestures: Leave PICO system gestures unchanged instead of
            switching them off through the enterprise settings UI.
        install: Reinstall the camera APK before starting (live mode).
        file: Recorded ``predictions.jsonl`` to replay instead of going live.
        playback_speed: Replay speed multiplier.
        loop: Loop the replay.
    """

    def __init__(
        self,
        fah_root: str = DEFAULT_FAH_ROOT,
        python: str = DEFAULT_FAH_PYTHON,
        duration: int = DEFAULT_DURATION_S,
        headless: bool = False,
        backbone: str = "s",
        keep_gestures: bool = True,
        install: bool = False,
        file: Optional[str] = None,
        playback_speed: float = 1.0,
        loop: bool = True,
    ) -> None:
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._left_hand: Optional[np.ndarray] = None
        self._right_hand: Optional[np.ndarray] = None
        self._last_update: float = 0.0
        self._finished = False
        self._process: Optional[subprocess.Popen] = None

        if file:
            self._records = self._load_recording(Path(file))
            self._playback_speed = playback_speed
            self._loop = loop
            self._thread = threading.Thread(target=self._run_replay, daemon=True)
        else:
            self._jsonl = self._start_launcher(Path(fah_root), Path(python), duration, headless,
                                               keep_gestures, install, backbone)
            self._thread = threading.Thread(target=self._run_tail, daemon=True)
        self._thread.start()

    # ── public API ────────────────────────────────────────────────────────

    def get_fingers_data(self) -> dict:
        empty = np.zeros((21, 3), dtype=np.float32)
        with self._lock:
            left = self._left_hand.copy() if self._left_hand is not None else empty.copy()
            right = self._right_hand.copy() if self._right_hand is not None else empty.copy()
        return {"left_fingers": left, "right_fingers": right}

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._stop_launcher()

    # ── live mode ─────────────────────────────────────────────────────────

    def _start_launcher(self, fah_root: Path, python: Path, duration: int, headless: bool,
                        keep_gestures: bool, install: bool, backbone: str = "s") -> Path:
        launcher = fah_root / LAUNCHER
        if not launcher.is_file():
            raise FileNotFoundError(f"FAH PICO launcher not found: {launcher} (set --pico-fah-root)")
        if not os.access(python, os.X_OK):
            raise FileNotFoundError(f"FAH Python not found: {python} (set --pico-fah-python)")
        if not 1 <= duration <= MAX_DURATION_S:
            raise ValueError(f"duration must be 1..{MAX_DURATION_S} seconds, got {duration}")

        session = time.strftime("%Y%m%d_%H%M%S") + "_anydex"
        output = fah_root / "output" / "pico_live" / session
        output.mkdir(parents=True, exist_ok=False)
        log_path = output / "anydex_launcher.log"

        command = ["bash", str(launcher), "live", "--output", str(output), "--seconds", str(duration),
                   "--backbone", backbone]
        if not install:
            command.append("--no-install")
        if keep_gestures:
            command += ["--gesture", "keep"]
        if headless:
            command.append("--no-window")
        env = {**os.environ, "PICO_CAMERA_PYTHON": str(python),
               "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")}
        # The local HTTP proxy cannot reach the headset over adb reverse.
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(key, None)
        # Own session so a plain exit can stop the whole tree; SIGINT runs the
        # live cleanup (stop the headset camera, restore gestures).
        self._process = subprocess.Popen(
            command, cwd=fah_root, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, text=True, bufsize=1,
        )
        atexit.register(self._stop_launcher)
        threading.Thread(target=self._pump_log, args=(log_path,), daemon=True).start()
        print(f"  PICO FAH: session {output}")
        print(f"  PICO FAH: launcher log {log_path}")
        return output / "predictions.jsonl"

    def _pump_log(self, log_path: Path) -> None:
        """Mirror launcher output to its log; echo it until the first frame."""
        assert self._process is not None and self._process.stdout is not None
        with open(log_path, "w", encoding="utf-8") as log:
            for line in self._process.stdout:
                log.write(line)
                log.flush()
                if self._last_update == 0.0:
                    print(f"  [pico_fah] {line.rstrip()}", flush=True)
        code = self._process.wait()
        if not self._stop.is_set():
            print(f"  [pico_fah] launcher exited with status {code}; see {log_path}", flush=True)
            # No more frames will arrive; the teleop loops stop on _finished.
            self._finished = True

    def _stop_launcher(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=_STOP_GRACE_S)
            return
        except subprocess.TimeoutExpired:
            pass
        except ProcessLookupError:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
                process.wait(timeout=3.0)
                return
            except (subprocess.TimeoutExpired, ProcessLookupError):
                continue

    def _run_tail(self) -> None:
        while not self._jsonl.exists():
            if self._stop.is_set() or self._finished:
                return
            self._stop.wait(0.2)
        with open(self._jsonl, "r", encoding="utf-8") as f:
            pending = ""
            while not self._stop.is_set():
                chunk = f.readline()
                if not chunk:
                    if self._finished:
                        return
                    self._stop.wait(_POLL_S)
                    continue
                pending += chunk
                if not pending.endswith("\n"):
                    continue  # partial line; the writer flushes whole records
                parsed = _parse_record(pending)
                pending = ""
                if parsed is not None:
                    self._publish(parsed)

    # ── replay mode ───────────────────────────────────────────────────────

    @staticmethod
    def _load_recording(path: Path) -> list[dict]:
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        if not path.is_file():
            raise FileNotFoundError(f"Recording file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            records = [r for r in map(_parse_record, f) if r is not None and r["t"] is not None]
        if not records:
            raise ValueError(f"No timestamped records in {path}")
        print(f"Loaded PICO FAH recording: {path}")
        print(f"  Total frames: {len(records)}  Duration: {records[-1]['t'] - records[0]['t']:.2f}s")
        return records

    def _run_replay(self) -> None:
        records = self._records
        while not self._stop.is_set():
            start = time.monotonic()
            base = records[0]["t"]
            for record in records:
                delay = (record["t"] - base) / self._playback_speed - (time.monotonic() - start)
                if delay > 0 and self._stop.wait(delay):
                    return
                self._publish(record)
            if not self._loop:
                self._finished = True
                return

    def _publish(self, parsed: dict) -> None:
        # A hand missing from a frame is dropped, not held, as in pico_umetrack;
        # the teleop loop keeps the last robot target when a hand is absent.
        with self._lock:
            self._left_hand = parsed["left"]
            self._right_hand = parsed["right"]
            self._last_update = time.monotonic()
