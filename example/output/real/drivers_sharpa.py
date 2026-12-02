"""Direct Python-SDK output driver for Sharpa Wave / Wave SE."""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

from .base import HandOutput


_SDK_ROOT = Path("/opt/sharpa-wave-sdk")

# Order defined by Sharpa SDK 5.1.0 sample/python/sharpa_wave_example.py
# (22 angles in radians).
_WAVE_JOINT_NAMES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_DIP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC_FE", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)


def _wave_sdk_positions(qpos: np.ndarray, joint_names: list[str]) -> list[float]:
    """Map project URDF joints into Sharpa's documented 22-joint order."""
    values = np.asarray(qpos, dtype=np.float64)
    if values.ndim != 1 or values.size != len(joint_names):
        raise ValueError(
            f"Sharpa expects one position per retarget joint; got {values.shape} "
            f"for {len(joint_names)} names"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Sharpa joint target contains NaN or Inf")

    by_name: dict[str, float] = {}
    for name, value in zip(joint_names, values):
        short_name = name.removeprefix("right_").removeprefix("left_")
        # Project URDF aliases differ from SDK names for these two joints.
        if short_name == "thumb_IP":
            short_name = "thumb_DIP"
        elif short_name == "pinky_CMC":
            short_name = "pinky_CMC_FE"
        if short_name in by_name:
            raise ValueError(f"Duplicate Sharpa joint mapping for {short_name}")
        by_name[short_name] = float(value)

    missing = [name for name in _WAVE_JOINT_NAMES if name not in by_name]
    if missing:
        raise ValueError("Retarget model is missing Sharpa joints: " + ", ".join(missing))
    return [by_name[name] for name in _WAVE_JOINT_NAMES]


def _load_sharpa_sdk():
    """Load the installed native SDK extension from the official install path."""
    python_dir = _SDK_ROOT / "python"
    library = _SDK_ROOT / "lib" / "libsharpa-wave-sdk.so"
    if not python_dir.is_dir() or not library.is_file():
        raise ImportError(
            "Sharpa SDK not found at /opt/sharpa-wave-sdk. Install the official "
            "Sharpa Wave SDK package first."
        )
    if str(python_dir) not in sys.path:
        sys.path.insert(0, str(python_dir))
    try:
        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        from sharpa import ControlMode, ControlSource, HandSide, SharpaWaveManager
    except Exception as exc:
        raise ImportError(
            f"Could not load Sharpa SDK for Python {sys.version_info.major}."
            f"{sys.version_info.minor}. Use the project's Python 3.10 environment."
        ) from exc
    return ControlMode, ControlSource, HandSide, SharpaWaveManager


class SharpaWavePythonOutput(HandOutput):
    """Control a Wave hand directly through Sharpa's Python SDK (no ROS)."""

    def __init__(
        self,
        hand_side: str,
        connect_timeout: float = 10.0,
        speed_coeff: float = 0.5,
        current_coeff: float = 0.6,
    ):
        if hand_side.lower() not in ("left", "right"):
            raise ValueError(f"hand_side must be left or right, got {hand_side!r}")
        if connect_timeout <= 0:
            raise ValueError("Sharpa connect timeout must be positive")
        if not 0 < speed_coeff <= 1:
            raise ValueError("Sharpa speed coefficient must be in (0, 1]")
        if not 0 < current_coeff <= 1:
            raise ValueError("Sharpa current coefficient must be in (0, 1]")

        ControlMode, ControlSource, HandSide, SharpaWaveManager = _load_sharpa_sdk()
        self._manager = SharpaWaveManager.get_instance()
        self._hand = None
        self._closed = False

        deadline = time.monotonic() + connect_timeout
        while time.monotonic() < deadline:
            devices = self._manager.get_all_device_sn()
            if devices:
                break
            time.sleep(0.2)
        else:
            self._manager.disconnect_all()
            raise TimeoutError(
                f"No Sharpa Wave device discovered within {connect_timeout:g}s. "
                "Check that the hand is powered, connected, and Sharpa Pilot is closed."
            )

        side = HandSide.RIGHT if hand_side.lower() == "right" else HandSide.LEFT
        try:
            # This teleop path only consumes joint commands; tactile data is
            # unused. Skip the tactile receiver so SDK start() does not try to
            # bind the hand's configured host IP (192.168.10.240), which may
            # not be assigned to this computer's active NIC.
            self._hand = self._manager.connect(side, True)
            self._check(self._hand.set_control_mode(ControlMode.POSITION), "set position mode")
            self._check(self._hand.set_speed_coeff(speed_coeff), "set speed coefficient")
            self._check(self._hand.set_current_coeff(current_coeff), "set current coefficient")
            self._check(self._hand.set_control_source(ControlSource.SDK), "set SDK control source")
            self._check(self._hand.set_enable_state(True), "enable hand")
            if not self._hand.start():
                raise RuntimeError("Sharpa SDK failed to start the hand")
        except Exception:
            self.close()
            raise

        print(
            f"Connected directly to Sharpa Wave {hand_side.lower()} hand via Python SDK "
            f"(speed={speed_coeff:g}, current={current_coeff:g})"
        )

    @staticmethod
    def _check(error, operation: str) -> None:
        if getattr(error, "code", 0) != 0:
            raise RuntimeError(
                f"Sharpa SDK failed to {operation}: "
                f"{getattr(error, 'message', error)}"
            )

    def send(self, qpos: np.ndarray, joint_names: list[str]) -> None:
        if self._hand is None or self._closed:
            raise RuntimeError("Sharpa Python SDK output is not connected")
        positions = _wave_sdk_positions(qpos, joint_names)
        self._check(
            self._hand.set_joint_position(positions, True),
            "send joint position command",
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        hand, self._hand = self._hand, None
        if hand is not None:
            try:
                hand.set_enable_state(False)
            except Exception:
                pass
            try:
                hand.stop()
            except Exception:
                pass
            try:
                hand.destroy()
            except Exception:
                pass
        manager = getattr(self, "_manager", None)
        if manager is not None:
            try:
                manager.disconnect_all()
            except Exception:
                pass


__all__ = ["SharpaWavePythonOutput", "_wave_sdk_positions"]
