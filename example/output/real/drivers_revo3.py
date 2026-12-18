"""BrainCo Revo3 real-hand output through the official Python SDK (bc-revo3-sdk).

Install the SDK wheel into the same environment, e.g. for v2.3.5 on Linux x86_64:

    pip install https://app.brainco.cn/universal/bc-revo3-sdk/libs/v2.3.5/\
bc_revo3_sdk-2.3.5-cp310-abi3-manylinux_2_31_x86_64.whl

The SDK is asyncio based while ``HandOutput.send`` is called synchronously from
the teleop control loop.  This driver therefore runs its own event loop in a
background thread: ``send`` only stores the newest target, and the loop streams
position commands through a Motion servo session at a fixed rate.

Safety measures:
- the connected device must report the requested hand side and 21 joints;
- motion is refused when the health snapshot reports motor faults;
- targets are clipped to the device's own read-back joint limits;
- every joint is rate limited (``max_speed_deg_s``), so the hand ramps from its
  current pose to the first target and never jumps on input glitches;
- until the first target arrives the current pose is streamed (hold).
"""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np

from .base import HandOutput

REVO3_NUM_JOINTS = 21
DEFAULT_SLAVE_ID = {"left": 126, "right": 127}

# SDK logical joint order J0..J20 expressed as URDF joint-name suffixes (after
# the "left_"/"right_" prefix).  The URDF thumb names are shifted against the
# SDK's anatomical names: URDF thumb_MCP is J16 "CMC Flex", thumb_PIP is J17
# "MCP", thumb_DIP is J18 "IP", thumb_CMP is J19 "CMC Abd" and thumb_CMR is
# J20 "CMC Rotation".  Joint limits of URDF and device match one-to-one.
REVO3_SDK_JOINT_SUFFIXES = (
    "little_MPR_joint", "little_MCP_joint", "little_PIP_joint", "little_DIP_joint",  # J0-J3
    "ring_MPR_joint", "ring_MCP_joint", "ring_PIP_joint", "ring_DIP_joint",          # J4-J7
    "middle_MPR_joint", "middle_MCP_joint", "middle_PIP_joint", "middle_DIP_joint",  # J8-J11
    "index_MPR_joint", "index_MCP_joint", "index_PIP_joint", "index_DIP_joint",      # J12-J15
    "thumb_MCP_joint",  # J16 CMC flexion
    "thumb_PIP_joint",  # J17 MCP
    "thumb_DIP_joint",  # J18 IP
    "thumb_CMP_joint",  # J19 CMC abduction
    "thumb_CMR_joint",  # J20 CMC rotation
)

# Motor status bits treated as faults (OverCurrent, OverVoltage, UnderVoltage,
# CurrentSpike, CalibrationFailed), as in the SDK quickstart example.
_MOTOR_FAULT_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5)


def revo3_sdk_indices(joint_names: list[str]) -> list[int]:
    """Return, for each SDK joint J0..J20, the index into the retarget qpos."""
    index_by_suffix = {}
    for idx, name in enumerate(joint_names):
        name = str(name)
        for prefix in ("left_", "right_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        index_by_suffix[name] = idx
    missing = [s for s in REVO3_SDK_JOINT_SUFFIXES if s not in index_by_suffix]
    if missing:
        raise ValueError(f"Retarget output is missing Revo3 joints: {missing}")
    return [index_by_suffix[s] for s in REVO3_SDK_JOINT_SUFFIXES]


def revo3_sdk_positions(qpos: np.ndarray, joint_names: list[str]) -> np.ndarray:
    """Convert retarget qpos (radians, Pinocchio order) to SDK degrees J0..J20."""
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.shape != (len(joint_names),):
        raise ValueError(f"qpos shape {qpos.shape} does not match {len(joint_names)} joint names")
    return np.degrees(qpos[revo3_sdk_indices(joint_names)])


def _load_sdk():
    try:
        from bc_revo3_sdk import main_mod as sdk
    except ImportError as exc:
        raise RuntimeError(
            "BrainCo Revo3 SDK is not installed. Install the bc-revo3-sdk wheel "
            "(see example/output/real/drivers_revo3.py)."
        ) from exc
    return sdk


def _side_name(hand_side_value) -> str:
    text = getattr(hand_side_value, "name", str(hand_side_value))
    return text.split(".")[-1].lower()


class Revo3Output(HandOutput):
    """Stream retargeted joint targets to a BrainCo Revo3 hand."""

    def __init__(
        self,
        hand_side: str = "right",
        port: str | None = None,
        slave_id: int | None = None,
        command_hz: float = 100.0,
        max_speed_deg_s: float = 300.0,
        command_timeout_ms: int = 100,
        connect_timeout: float = 15.0,
        open_on_exit: bool = False,
        dry_run: bool = False,
    ):
        if hand_side not in DEFAULT_SLAVE_ID:
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")
        if command_hz <= 0 or max_speed_deg_s <= 0:
            raise ValueError("command_hz and max_speed_deg_s must be positive")
        self._hand_side = hand_side
        self._port = port
        self._slave_id = DEFAULT_SLAVE_ID[hand_side] if slave_id is None else int(slave_id)
        self._command_hz = float(command_hz)
        self._max_step_deg = float(max_speed_deg_s) / self._command_hz
        self._command_timeout_ms = int(command_timeout_ms)
        self._open_on_exit = bool(open_on_exit)
        self._dry_run = bool(dry_run)

        self._indices: list[int] | None = None
        self._indices_key: tuple[str, ...] | None = None
        self._target_lock = threading.Lock()
        self._target_deg: np.ndarray | None = None
        self._error: BaseException | None = None
        self._closed = False
        self._stop = threading.Event()
        self._last_print = 0.0

        self._sdk = None
        self._manager = None
        self._hand = None
        self._session = None
        self._min_deg = None
        self._max_deg = None
        self._loop = None
        self._thread = None
        self._stream_future = None

        if self._dry_run:
            print("Revo3 dry-run enabled: no hardware connection, printing SDK targets (deg).")
            return

        self._sdk = _load_sdk()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="revo3-sdk", daemon=True)
        self._thread.start()
        try:
            asyncio.run_coroutine_threadsafe(self._connect(), self._loop).result(timeout=connect_timeout)
        except BaseException:
            self.close()
            raise
        self._stream_future = asyncio.run_coroutine_threadsafe(self._stream(), self._loop)

    # ------------------------------------------------------------------ async side
    async def _connect(self) -> None:
        sdk = self._sdk
        self._manager = sdk.Manager()
        self._hand = await self._manager.connect_auto(port=self._port, slave_id=self._slave_id)
        hand = self._hand

        layout = hand.joint_layout
        if layout is None or layout.joint_count != REVO3_NUM_JOINTS:
            raise RuntimeError(f"Expected a 21-joint Revo3 layout, got {layout and layout.joint_count}")
        info = hand.device_info
        device_side = _side_name(info.hand_side) if info is not None else "unknown"
        if device_side != self._hand_side:
            raise RuntimeError(
                f"Connected Revo3 is a {device_side} hand (slave_id={hand.slave_id}), "
                f"but --hand {self._hand_side} was requested"
            )

        health = await hand.health.snapshot()
        faults = {
            j: f"0x{code:04X}" for j, code in enumerate(health.motor_fault_codes)
            if code & _MOTOR_FAULT_MASK
        }
        if (faults or health.faulted_motor_count or health.error_code
                or health.safety_state in (sdk.SafetyState.Faulted, sdk.SafetyState.RecoveryRequired)):
            raise RuntimeError(
                f"Refusing to move Revo3: faults={faults}, safety={health.safety_state}, "
                f"error_code={health.error_code}, faulted_motor_count={health.faulted_motor_count}"
            )

        config = await hand.config.snapshot()
        self._min_deg = np.asarray(config.joint_min_position_deg, dtype=np.float64)
        self._max_deg = np.asarray(config.joint_max_position_deg, dtype=np.float64)
        state = await hand.state.snapshot()
        self._current_deg = np.clip(
            np.asarray(state.positions_deg, dtype=np.float64), self._min_deg, self._max_deg
        )
        self._session = hand.motion.open_servo(command_timeout_ms=self._command_timeout_ms)
        print(
            f"Revo3 connected: {device_side} hand, slave_id={hand.slave_id}, "
            f"sn={getattr(info, 'serial_number', '?')}, "
            f"stream={self._command_hz:g} Hz, max_speed={self._max_step_deg * self._command_hz:g} deg/s"
        )

    async def _stream(self) -> None:
        period = 1.0 / self._command_hz
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                with self._target_lock:
                    target = None if self._target_deg is None else self._target_deg.copy()
                if target is not None:
                    step = np.clip(target - self._current_deg, -self._max_step_deg, self._max_step_deg)
                    self._current_deg = self._current_deg + step
                # Before the first target this streams the start pose (hold).
                await self._session.send_position(self._current_deg.tolist())
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay < 0:  # overrun: skip missed ticks instead of bursting
                    next_tick = time.monotonic()
                    delay = 0.0
                await asyncio.sleep(delay)
        except BaseException as exc:  # surfaced to the control loop by send()
            self._error = exc
            raise

    async def _shutdown(self) -> None:
        try:
            if self._session is not None and self._open_on_exit and self._error is None:
                self._session.close()
                self._session = None
                zero = np.clip(np.zeros(REVO3_NUM_JOINTS), self._min_deg, self._max_deg)
                motion = await self._hand.motion.move_to(zero.tolist(), duration=1.5)
                await motion.wait(timeout=5.0)
        finally:
            if self._session is not None:
                self._session.close()
                self._session = None
            if self._hand is not None:
                await self._hand.close()
                self._hand = None
            if self._manager is not None:
                await self._manager.close()
                self._manager = None

    # ------------------------------------------------------------------ sync API
    def send(self, qpos: np.ndarray, joint_names: list[str]) -> None:
        if self._closed:
            raise RuntimeError("Revo3 output is closed")
        if self._error is not None:
            raise RuntimeError(f"Revo3 streaming stopped: {self._error!r}") from self._error

        key = tuple(str(n) for n in joint_names)
        if key != self._indices_key:
            self._indices = revo3_sdk_indices(list(key))
            self._indices_key = key
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape != (len(key),):
            raise ValueError(f"qpos shape {qpos.shape} does not match {len(key)} joint names")
        target = np.degrees(qpos[self._indices])

        if self._dry_run:
            now = time.monotonic()
            if now - self._last_print >= 0.5:
                self._last_print = now
                print("Revo3 J0..J20 (deg):", np.round(target, 1).tolist())
            return

        target = np.clip(target, self._min_deg, self._max_deg)
        with self._target_lock:
            self._target_deg = target

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._loop is None:
            return
        try:
            if self._stream_future is not None:
                try:
                    self._stream_future.result(timeout=2.0)
                except BaseException:
                    pass
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop).result(timeout=10.0)
        except BaseException as exc:
            print(f"Revo3 shutdown warning: {exc!r}")
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2.0)


__all__ = ["Revo3Output", "revo3_sdk_indices", "revo3_sdk_positions", "REVO3_SDK_JOINT_SUFFIXES"]
