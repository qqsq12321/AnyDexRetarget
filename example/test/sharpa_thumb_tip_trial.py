"""Sharpa trial B: continuous wrist-relative thumb tip position only.

The other four fingers keep the stock FullHandVec targets and loss.  Import
``build_retargeter`` and pass a YAML-loaded Sharpa config; no YAML edits needed.
"""

from copy import deepcopy

import numpy as np

from anydexretarget.optimizer.analytical_optimizer import AdaptiveOptimizerAnalytical
from anydexretarget.retarget import Retargeter


class _ThumbTipOptimizer(AdaptiveOptimizerAnalytical):
    def __init__(self, config):
        super().__init__(config)
        retarget = config['retarget']
        scale = retarget.get('thumb_tip_scale')
        self.thumb_tip_scale = (
            self._calibrated_tip_scale() if scale is None else float(scale)
        )
        if not np.isfinite(self.thumb_tip_scale) or self.thumb_tip_scale <= 0.0:
            raise ValueError('retarget.thumb_tip_scale must be finite and positive')
        if not np.isfinite(self.w_pos) or self.w_pos <= 0.0:
            raise ValueError('retarget.w_thumb_tip_pos (or w_pos) must be finite and positive')

        # This is a fixed objective mask, NOT the dynamic pinch alpha. The
        # inherited pinch diagnostics still report all zeros, even at contact.
        self._tip_mask = np.zeros(self.num_fingers, dtype=np.float64)
        self._tip_mask[0] = 1.0

    def _calibrated_tip_scale(self):
        """Collapse per-span calibration to one constant, not per-frame directions."""
        scales = self.segment_scaling_full[0]
        if not np.all(np.isfinite(scales) & (scales > 0.0)):
            raise ValueError('retarget.segment_scaling.thumb must be finite and positive')
        point_ids = [
            self.origin_indices[0], self.link1_indices[0], self.link3_indices[0],
            self.link4_indices[0], self.task_indices[0],
        ]
        offsets = self.computed_link_offsets[point_ids]
        # Measure nominal morphology; virtual wrist shifts belong to FK
        # residuals, not to the human scale calibration.
        offsets[0] = 0.0
        points = self.robot.compute_points_batch(
            self.neutral_qpos, [self.computed_link_indices[i] for i in point_ids],
            offsets,
        )
        robot_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        # The ratios were calibrated as robot length / human length.  Using
        # their aggregate avoids overweighting a large scale on a short span.
        return float(robot_lengths.sum() / np.sum(robot_lengths / scales))

    def _compute_adaptive_targets(self, mediapipe_keypoints, alphas=None):
        # Do not read thumb MCP, PIP or IP measurements into any target. Fill
        # the unused FullHandVec thumb rows with dummy wrist-based targets.
        non_thumb_keypoints = mediapipe_keypoints.copy()
        non_thumb_keypoints[1:5] = non_thumb_keypoints[self.MP_ORIGIN_IDX]
        full = self._compute_full_hand_vectors(
            non_thumb_keypoints, self.segment_scaling_full,
            self.lateral_scaling, self.lateral_axis,
        )
        # The base helper scales tip - wrist, then applies target_offset (m).
        # FK measures tip - virtual wrist with robot.origin_offset already
        # applied to the robot wrist, so don't subtract that offset here too.
        tips = self._compute_tip_vectors(mediapipe_keypoints, self.thumb_tip_scale)
        return tips, np.zeros_like(tips), full

    def _loss_and_grad_analytical(
        self, qpos, target_tip_vectors, target_tip_dirs, target_full_hand_vectors,
        alphas, last_qpos, thumb_tip_target=None,
    ):
        return super()._loss_and_grad_analytical(
            qpos, target_tip_vectors, target_tip_dirs, target_full_hand_vectors,
            self._tip_mask, last_qpos,
        )


def build_retargeter(config):
    """Return a stock Retargeter interface with the isolated trial optimizer.

    Optional retarget settings: ``thumb_tip_scale`` (uniform wrist-to-tip
    scale) and ``w_thumb_tip_pos`` (defaults to the existing ``w_pos``).
    Hand side comes from ``optimizer.hand_side``, defaulting to right.
    """
    config = deepcopy(config)
    if config.get('robot', {}).get('type') != 'sharpa_hand':
        raise ValueError('Trial B requires robot.type: sharpa_hand')
    optimizer = config.setdefault('optimizer', {})
    optimizer['type'] = 'AdaptiveOptimizerAnalytical'
    retarget = config.setdefault('retarget', {})
    retarget.update(
        enable_pinch_optimization=False,
        w_contact=0.0,
        w_dir=0.0,
        w_thumb_full_hand=0.0,
        w_thumb_outward=0.0,
        w_thumb_mcp_lateral=0.0,
        thumb_joint_signs={},
        thumb_posture={},
        thumb_positive_curve={},  # Don't move the fitted tip after filtering.
        w_pos=float(retarget.get('w_thumb_tip_pos', retarget.get('w_pos', 1.0))),
    )
    # Keep the stock public pipeline, without editing or patching its factory.
    result = Retargeter.from_config(config, optimizer.get('hand_side', 'right'))
    result.optimizer = _ThumbTipOptimizer(config)
    return result
