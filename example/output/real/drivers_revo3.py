"""Real-hand output driver for BrainCo Revo3 via the official ``bc-revo3-sdk`` 2.x.

The retargeter emits URDF joint angles in radians in Pinocchio order
(index, little, middle, ring, thumb; alphabetical by joint name).  The SDK
expects 21 logical joints J0..J20 in degrees in a different order:

    Pinky J0-3, Ring J4-7, Middle J8-11, Index J12-15, Thumb J16-20,
    each finger [Abd, MCP, PIP, DIP].

The URDF thumb joints are shifted against anatomy (see
``assets/revo3_hand/SOURCE.md``): URDF ``thumb_MCP`` is the CMC flexion,
``thumb_PIP`` the anatomical MCP and ``thumb_DIP`` the IP joint, while
``thumb_CMP`` / ``thumb_CMR`` are CMC abduction / rotation.  Mapping is done
by joint name so the output order of the retargeter does not matter.

One SDK ``Manager`` owns the connection; the latest target is streamed to the
hand from a background asyncio task at ``rate_hz`` while ``send()`` is called
synchronously from the teleop loop.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any

import numpy as np

from .base import HandOutput

LOG = logging.getLogger(__name__)

REVO3_JOINT_COUNT = 21
SIDES = ("left", "right")
DEFAULT_SLAVE_IDS = {"left": 126, "right": 127}

# URDF joint suffix (after the side prefix and trailing "_joint") -> SDK J index.
_URDF_JOINT_TO_SDK_INDEX = {
    "little_MPR": 0,
    "little_MCP": 1,
    "little_PIP": 2,
    "little_DIP": 3,
    "ring_MPR": 4,
    "ring_MCP": 5,
    "ring_PIP": 6,
    "ring_DIP": 7,
    "middle_MPR": 8,
    "middle_MCP": 9,
    "middle_PIP": 10,
    "middle_DIP": 11,
    "index_MPR": 12,
    "index_MCP": 13,
    "index_PIP": 14,
    "index_DIP": 15,
    "thumb_MCP": 16,
    "thumb_PIP": 17,
    "thumb_DIP": 18,
    "thumb_CMP": 19,
    "thumb_CMR": 20,
}


class Revo3Error(RuntimeError):
    """Raised when the Revo3 SDK or its 21-joint mapping fails."""


def _load_sdk():
    try:
        from bc_revo3_sdk import main_mod as sdk
    except ImportError as exc:
        raise Revo3Error(
            "bc-revo3-sdk is not installed; install the BrainCo Revo3 SDK "
            "(e.g. pip install bc-revo3-sdk==2.2.1) first."
        ) from exc
    return sdk


def _joint_suffix(name: str) -> str:
    text = str(name)
    for prefix in ("left_", "right_"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if text.endswith("_joint"):
        text = text[: -len("_joint")]
    return text


def revo3_positions(qpos, joint_names) -> list[float]:
    """Map retarget joint angles (rad, any order) into SDK logical order (deg)."""
    values = np.asarray(qpos, dtype=np.float64)
    names = tuple(str(name) for name in joint_names)
    if len(names) != REVO3_JOINT_COUNT or values.shape != (REVO3_JOINT_COUNT,):
        raise Revo3Error(
            f"Expected {REVO3_JOINT_COUNT} joint values and names, "
            f"got shape {values.shape} and {len(names)} names"
        )
    if not np.all(np.isfinite(values)):
        raise Revo3Error("Revo3 hand target contains non-finite values")
    targets: list[float | None] = [None] * REVO3_JOINT_COUNT
    for name, value in zip(names, values):
        suffix = _joint_suffix(name)
        index = _URDF_JOINT_TO_SDK_INDEX.get(suffix)
        if index is None:
            raise Revo3Error(f"Unknown Revo3 joint name {name!r}")
        if targets[index] is not None:
            raise Revo3Error(f"Duplicate Revo3 joint for SDK J{index}: {name!r}")
        targets[index] = float(np.degrees(value))
    missing = [index for index, value in enumerate(targets) if value is None]
    if missing:
        raise Revo3Error(f"Missing Revo3 joints for SDK indices {missing}")
    return [float(value) for value in targets]


def _enum_side(value) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if name is None:
        name = str(value).rsplit(".", 1)[-1]
    return str(name).strip().lower()


class Revo3Output(HandOutput):
    """Drive one BrainCo Revo3 hand through the official Python SDK."""

    def __init__(
        self,
        hand_side: str = "right",
        *,
        sdk: Any | None = None,
        port: str | None = None,
        slave_id: int | None = None,
        command_timeout_ms: int = 200,
        rate_hz: float = 100.0,
        dry_run: bool = False,
    ):
        side = str(hand_side).lower()
        if side not in SIDES:
            raise ValueError(f"Revo3 hand_side must be left or right, got {hand_side!r}")
        if slave_id is not None and (
            isinstance(slave_id, bool) or not isinstance(slave_id, int) or not 0 <= slave_id <= 247
        ):
            raise ValueError(f"Invalid Revo3 slave ID: {slave_id!r}")
        if not np.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("Revo3 rate_hz must be finite and positive")
        min_timeout_ms = int(np.ceil(1000.0 / float(rate_hz)))
        if command_timeout_ms < min_timeout_ms:
            raise ValueError(
                f"command_timeout_ms={command_timeout_ms} must be at least "
                f"{min_timeout_ms} for rate_hz={rate_hz:g}"
            )

        self.hand_side = side
        self.port = port
        self.slave_id = slave_id
        self.command_timeout_ms = int(command_timeout_ms)
        self.rate_hz = float(rate_hz)
        self.dry_run = bool(dry_run)
        self._period = 1.0 / self.rate_hz

        self._sdk = None if self.dry_run else (sdk if sdk is not None else _load_sdk())
        self._lock = threading.Lock()
        self._target_deg: list[float] | None = None
        self._manager = None
        self._hand = None
        self._session = None
        self._stream_task = None
        self._stop = threading.Event()
        self._closed = False
        self._loop = None
        self._thread = None
        self._loop_started = threading.Event()

        if self.dry_run:
            return

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"revo3-{side}", daemon=True
        )
        self._thread.start()
        if not self._loop_started.wait(timeout=5.0):
            self._shutdown_loop()
            raise Revo3Error("Revo3 event loop did not start")
        try:
            self._call(self._async_connect(), timeout=30.0)
        except Exception as exc:
            self._shutdown_loop()
            if isinstance(exc, Revo3Error):
                raise
            raise Revo3Error(f"Revo3 hand setup failed: {exc}") from exc

    # -- HandOutput interface ----------------------------------------------

    def send(self, qpos: np.ndarray, joint_names: list[str]) -> None:
        if self._closed:
            raise Revo3Error("Revo3 output is closed")
        degrees = revo3_positions(qpos, joint_names)
        if self.dry_run:
            with self._lock:
                self._target_deg = degrees
            return
        with self._lock:
            self._target_deg = degrees

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.dry_run:
            return
        self._stop.set()
        try:
            self._call(self._close_async_resources(), timeout=10.0)
        except Exception as exc:
            LOG.warning("Failed to close Revo3 hand cleanly: %s", exc)
        finally:
            self._shutdown_loop()

    # -- event loop thread -------------------------------------------------

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(self._loop_started.set)
        self._loop.run_forever()

    def _shutdown_loop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.close()
            except Exception:
                pass

    def _call(self, coro, *, timeout: float = 30.0):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            future.cancel()
            raise Revo3Error("Revo3 SDK operation timed out") from None

    # -- connection and streaming ------------------------------------------

    def _select_device(self, devices):
        explicit = self.slave_id
        if explicit is not None:
            candidates = [
                device for device in devices
                if int(getattr(device, "slave_id", -1)) == explicit
            ]
        else:
            candidates = [
                device for device in devices
                if _enum_side(getattr(device, "hand_side", None)) == self.hand_side
            ]
            if not candidates:
                candidates = [
                    device for device in devices
                    if _enum_side(getattr(device, "hand_side", None)) is None
                    and int(getattr(device, "slave_id", -1)) == DEFAULT_SLAVE_IDS[self.hand_side]
                ]
            if not candidates and len(devices) == 1:
                device_side = _enum_side(getattr(devices[0], "hand_side", None))
                if device_side in (None, self.hand_side):
                    candidates = list(devices)
        if not candidates:
            found = ", ".join(
                f"side={_enum_side(getattr(device, 'hand_side', None))} "
                f"slave_id={getattr(device, 'slave_id', '?')} "
                f"port={getattr(device, 'port_name', '?')}"
                for device in devices
            ) or "none"
            hint = (
                f"pass --revo3-slave-id (default {DEFAULT_SLAVE_IDS[self.hand_side]} "
                f"for a {self.hand_side} hand)"
            )
            raise Revo3Error(
                f"No Revo3 {self.hand_side} hand found (detected: {found}); {hint}"
            )
        if len(candidates) > 1:
            raise Revo3Error(
                f"Multiple Revo3 candidates for {self.hand_side}: slave_ids="
                f"{[getattr(device, 'slave_id', None) for device in candidates]}; "
                "pass --revo3-slave-id"
            )
        return candidates[0]

    async def _async_connect(self) -> None:
        sdk = self._sdk
        manager = sdk.Manager()
        self._manager = manager
        try:
            if self.port is None:
                devices = await manager.discover(scan_all=True)
            else:
                devices = await manager.discover(scan_all=True, port=self.port)
            if not devices:
                raise Revo3Error(
                    "No Revo3 device detected; check the USB/CANFD adapter and serial permissions"
                )
            device = self._select_device(devices)
            hands = await manager.connect_all([device])
            if len(hands) != 1:
                raise Revo3Error(f"Manager returned {len(hands)} Revo3 hands for 1 selected device")
            self._hand = hands[0]

            state = await self._hand.state.snapshot()
            positions = np.asarray(getattr(state, "positions_deg", []), dtype=np.float64)
            if positions.shape != (REVO3_JOINT_COUNT,):
                raise Revo3Error(
                    f"Revo3 hand reported {positions.shape} positions, expected ({REVO3_JOINT_COUNT},)"
                )
            with self._lock:
                self._target_deg = [float(value) for value in positions]

            self._session = self._hand.motion.open_servo(
                command_timeout_ms=self.command_timeout_ms
            )
            info = getattr(self._hand, "device_info", None)
            LOG.info(
                "Revo3 %s hand connected (SN=%s, slave_id=%s)",
                self.hand_side,
                getattr(info, "serial_number", "?"),
                getattr(self._hand, "slave_id", "?"),
            )
            self._stream_task = asyncio.create_task(self._stream_loop())
        except BaseException:
            await self._close_async_resources()
            raise

    async def _stream_loop(self) -> None:
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                with self._lock:
                    target = self._target_deg
                if self._session is not None and target is not None:
                    await self._session.send_position(list(target))
                next_tick += self._period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    next_tick = time.monotonic()  # Skip missed ticks; never queue a burst.
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.error("Revo3 hand streaming failed: %s", exc)

    async def _close_async_resources(self) -> None:
        task, self._stream_task = self._stream_task, None
        if task is not None:
            self._stop.set()
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except BaseException:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
        session, self._session = self._session, None
        if session is not None:
            try:
                session.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 servo session: %s", exc)
        hand, self._hand = self._hand, None
        if hand is not None:
            try:
                await hand.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 hand: %s", exc)
        manager, self._manager = self._manager, None
        if manager is not None:
            try:
                await manager.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 manager: %s", exc)


__all__ = [
    "Revo3Output",
    "Revo3Error",
    "REVO3_JOINT_COUNT",
    "DEFAULT_SLAVE_IDS",
    "revo3_positions",
]
