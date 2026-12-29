"""Unified retargeting interface for Wuji Hand.

Provides a high-level interface that handles:
- MediaPipe coordinate transformation
- Optional rotation adjustment
- Optimizer selection (TipDirVec/FullHandVec/Adaptive)
- Low-pass filtering

Usage:
    retargeter = Retargeter.from_yaml("config/mediapipe/mediapipe_shadow_hand.yaml", hand_side="right")
    qpos = retargeter.retarget(raw_keypoints)  # (21, 3) -> (20,)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .optimizer import BaseOptimizer, LPFilter
from .mediapipe import apply_mediapipe_transformations


def _resolve_hand_side_config(value, hand_side: str):
    """Resolve an optional left/right configuration section.

    Flat dictionaries remain backward compatible.  A side-aware dictionary may
    contain shared keys plus ``default``, ``left`` and ``right`` sections; the
    selected hand section overrides the shared/default values.
    """
    if not isinstance(value, dict) or not ({"left", "right", "default"} & set(value)):
        return value

    shared = {
        key: item
        for key, item in value.items()
        if key not in {"left", "right", "default"}
    }
    default = value.get("default", {})
    side_value = value.get(hand_side, {})
    if not isinstance(default, dict):
        raise ValueError("Side-aware config field 'default' must be a dictionary")
    if not isinstance(side_value, dict):
        raise ValueError(
            f"Side-aware config field '{hand_side}' must be a dictionary"
        )
    return {**shared, **default, **side_value}


class Retargeter:
    """Unified retargeting interface for Wuji Hand.

    Encapsulates the complete retargeting pipeline:
    1. MediaPipe coordinate transformation (raw -> wrist frame)
    2. Optional rotation adjustment (configured via mediapipe_rotation)
    3. IK optimization (TipDirVec/FullHandVec/Adaptive)
    4. Low-pass filtering for smooth output

    Attributes:
        optimizer: The underlying optimizer instance
        lp_filter: Low-pass filter for smoothing
        hand_side: 'left' or 'right'
    """

    def __init__(self, config: dict, hand_side: str = "right"):
        """Initialize retargeter.

        Args:
            config: Configuration dict (from YAML)
            hand_side: 'left' or 'right'
        """
        self.config = config
        self.hand_side = hand_side.lower()

        if self.hand_side not in ['left', 'right']:
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side}")

        # Ensure hand_side in config
        if 'optimizer' not in config:
            config['optimizer'] = {}
        config['optimizer']['hand_side'] = self.hand_side

        # Create optimizer
        self.optimizer = BaseOptimizer.from_config(config)

        # Create low-pass filter
        retarget_config = config.get('retarget', {})
        lp_alpha = retarget_config.get('lp_alpha', 0.2)
        self.lp_filter = LPFilter(lp_alpha)

        # Optional rotation adjustment applied to the transformed keypoints.
        self.rotation_xyz = _resolve_hand_side_config(
            retarget_config.get('mediapipe_rotation', {}), self.hand_side
        )

        # Optional output-side finger flexion gain: multiply MCP/PIP/DIP angles
        # of each chain by a factor that ramps from 1 (open) to ``gain`` as the
        # finger's total flexion reaches ``ref_deg``.
        self._flexion_gain = None
        gain_cfg = retarget_config.get('flexion_gain')
        if gain_cfg and gain_cfg.get('enabled', True):
            gain = float(gain_cfg.get('gain', 1.0))
            ref = float(gain_cfg.get('ref_deg', 0.0))
            if not np.isfinite([gain, ref]).all() or gain < 1.0 or ref < 0.0:
                raise ValueError('flexion_gain requires gain >= 1 and ref_deg >= 0')
            joint_index = {name: i for i, name in enumerate(self.optimizer.robot.dof_joint_names)}
            try:
                chains = [
                    [joint_index[str(name).format(side=self.hand_side)] for name in chain]
                    for chain in gain_cfg.get('chains', [])
                ]
            except KeyError as exc:
                raise ValueError(f'unknown flexion_gain joint: {exc}') from exc
            if not chains or any(len(chain) != 3 for chain in chains):
                raise ValueError('flexion_gain.chains must list [MCP, PIP, DIP] per finger')
            self._flexion_gain = {
                'gain': gain,
                'ref_rad': float(np.deg2rad(ref)),
                'chains': np.asarray(chains, dtype=int),
            }

    def _apply_flexion_gain(self, qpos: np.ndarray) -> np.ndarray:
        """Multiply finger flexion angles by a curl-dependent factor (output only)."""
        if self._flexion_gain is None:
            return qpos
        qpos = np.array(qpos, dtype=np.float64, copy=True)
        gain = self._flexion_gain['gain']
        ref = self._flexion_gain['ref_rad']
        for chain in self._flexion_gain['chains']:
            total = float(np.sum(qpos[chain]))
            s = 1.0 if ref <= 0.0 else float(np.clip(total / ref, 0.0, 1.0))
            factor = 1.0 + (gain - 1.0) * s
            qpos[chain] = np.clip(
                qpos[chain] * factor,
                self.optimizer.opt_lower_bounds[chain],
                self.optimizer.opt_upper_bounds[chain],
            )
        return qpos

    @classmethod
    def from_yaml(cls, yaml_path: str, hand_side: str = "right") -> "Retargeter":
        """Create retargeter from YAML configuration file.

        Args:
            yaml_path: Path to YAML configuration file
            hand_side: 'left' or 'right'

        Returns:
            Retargeter instance
        """
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return cls(config, hand_side)

    @classmethod
    def from_config(cls, config: dict, hand_side: str = "right") -> "Retargeter":
        """Create retargeter from configuration dict.

        Args:
            config: Configuration dict
            hand_side: 'left' or 'right'

        Returns:
            Retargeter instance
        """
        return cls(config, hand_side)

    def retarget(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
    ) -> np.ndarray:
        """Retarget raw MediaPipe keypoints to joint angles.

        Args:
            raw_keypoints: (21, 3) raw MediaPipe keypoints
            apply_filter: Whether to apply low-pass filter

        Returns:
            qpos: (20,) joint angles
        """
        # Apply coordinate transformation
        mediapipe_kp = apply_mediapipe_transformations(raw_keypoints, self.hand_side)

        # Apply rotation adjustment if configured
        if self.rotation_xyz:
            mediapipe_kp = self._apply_rotation(mediapipe_kp)

        # Solve IK
        qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            qpos = self.lp_filter.next(qpos)

        return self._apply_flexion_gain(qpos)

    def retarget_verbose(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """Retarget with verbose output for visualization.

        Args:
            raw_keypoints: (21, 3) raw MediaPipe keypoints
            apply_filter: Whether to apply low-pass filter

        Returns:
            Tuple of (qpos, verbose_dict) where verbose_dict contains:
                - mediapipe_kp: Transformed keypoints
                - qpos_unfiltered: Joint angles before filtering
                - qpos: Final joint angles
                - cost: Optimization cost
                - pinch_alphas: (AdaptiveOptimizer only) alpha values
        """
        # Apply coordinate transformation
        mediapipe_kp = apply_mediapipe_transformations(raw_keypoints, self.hand_side)

        # Apply rotation adjustment if configured
        if self.rotation_xyz:
            mediapipe_kp = self._apply_rotation(mediapipe_kp)

        # Solve IK
        qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            filtered_qpos = self.lp_filter.next(qpos)
        else:
            filtered_qpos = qpos
        filtered_qpos = self._apply_flexion_gain(filtered_qpos)

        # Build verbose dict
        verbose_dict = {
            'mediapipe_kp': mediapipe_kp.copy(),
            'qpos_unfiltered': qpos.copy(),
            'qpos': filtered_qpos.copy(),
            'cost': self.optimizer.compute_cost(qpos, mediapipe_kp),
        }

        # Add optimizer-specific data
        if hasattr(self.optimizer, '_compute_pinch_alpha'):
            verbose_dict['pinch_alphas'] = self.optimizer._compute_pinch_alpha(mediapipe_kp)

        return filtered_qpos, verbose_dict

    def _apply_rotation(self, keypoints: np.ndarray) -> np.ndarray:
        """Apply rotation adjustment to keypoints.

        Uses extrinsic XYZ Euler angles (rotations around fixed axes).

        Args:
            keypoints: (21, 3) keypoints in wrist frame

        Returns:
            Rotated keypoints
        """
        from scipy.spatial.transform import Rotation

        x_deg = self.rotation_xyz.get('x', 0.0)
        y_deg = self.rotation_xyz.get('y', 0.0)
        z_deg = self.rotation_xyz.get('z', 0.0)

        if x_deg == 0 and y_deg == 0 and z_deg == 0:
            return keypoints

        rot = Rotation.from_euler('xyz', [x_deg, y_deg, z_deg], degrees=True)
        return keypoints @ rot.as_matrix().T

    def reset_filter(self):
        """Reset low-pass filter state."""
        self.lp_filter.reset()

    def reset(self):
        """Reset all state (filter and optimizer)."""
        self.lp_filter.reset()
        self.optimizer.last_qpos = None

    @property
    def num_joints(self) -> int:
        """Number of joint angles."""
        return self.optimizer.num_joints


__all__ = ["Retargeter"]
