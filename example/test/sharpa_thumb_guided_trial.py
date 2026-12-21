"""Sharpa trial C: track the thumb tip, with a soft proximal direction guide.

Pass a YAML-loaded dict to build_retargeter(). No pinch/contact, FullHandVec,
thumb opening target or joint-command boost is applied in this trial.
"""

from copy import deepcopy

import nlopt
import numpy as np

from anydexretarget import BaseOptimizer, LPFilter, Retargeter
from anydexretarget.optimizer.utils import M_TO_CM, huber_loss_grad_np, huber_loss_np
from anydexretarget.retarget import _resolve_hand_side_config


_FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


class _ThumbGuidedOptimizer(BaseOptimizer):
    def __init__(self, config):
        super().__init__(config)
        opts = config.get('retarget', {})
        trial = opts.get('thumb_guided_trial', {})
        self.w_pos = float(opts.get('w_pos', 5.0))
        self.huber_delta_dir = float(opts.get('huber_delta_dir', 0.5))
        self.w_dir = np.full(5, float(opts.get('w_dir', 1.0)))
        self.w_dir[0] = float(trial.get('w_thumb_prox_dir', 2.0))
        slack_deg = float(trial.get('thumb_prox_slack_deg', 20.0))
        if not 0.0 <= slack_deg < 180.0:
            raise ValueError('thumb_prox_slack_deg must be in [0, 180)')
        self._dir_slack = np.array([2 * np.sin(np.deg2rad(slack_deg) / 2), 0, 0, 0, 0])

        # Four spans: wrist->root, root->proximal, proximal->distal, distal->tip.
        # Use calibrated spans only to construct NON-thumb tip positions.
        self._scales = np.ones((5, 4))
        for i, name in enumerate(_FINGERS):
            scale = np.asarray(opts.get('segment_scaling', {}).get(name, [1.] * 4), dtype=float)
            if scale.shape == (3,):
                scale = np.r_[1., scale]
            if scale.shape != (4,) or not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError(f'segment_scaling.{name} needs 3 or 4 positive finite values')
            self._scales[i] = scale
        # A fixed scalar preserves the measured wrist->tip ray and does not
        # depend on current CMC/MCP/IP landmarks (or on a robot neutral pose).
        default_scale = opts.get('finger_scaling', {}).get('thumb', self._scales[0].mean())
        self.thumb_tip_scale = float(trial.get('thumb_tip_scale', default_scale))
        if not np.isfinite(self.thumb_tip_scale) or self.thumb_tip_scale <= 0:
            raise ValueError('thumb_tip_scale must be positive and finite')
        self._lateral_scale = float(opts.get('lateral_scaling', 1.0))
        self._lateral_axis = int(opts.get('lateral_axis', 1))
        self._landmarks = np.column_stack((
            np.zeros(5, dtype=int), self.MP_MCP_INDICES, self.MP_PIP_INDICES,
            self.MP_DIP_INDICES, self.MP_TIP_INDICES,
        ))

        # A weak, zero-margin penalty distinguishes right-hand IK branches.
        # No fixed posture, IP bias, or minimum abduction. Do not copy right
        # joint signs to an uncalibrated left hand.
        self._branch_weight = float(trial.get('w_thumb_branch', 0.10))
        if not np.all(np.isfinite([self.w_pos, *self.w_dir, self._branch_weight])) or (
            min(self.w_pos, *self.w_dir, self._branch_weight) < 0
        ):
            raise ValueError('trial objective weights must be finite and non-negative')
        names = self.robot.dof_joint_names
        pairs = [('right_thumb_CMC_AA', -1.), ('right_thumb_MCP_FE', 1.)]
        pairs = [(name, sign) for name, sign in pairs if self.hand_side == 'right' and name in names]
        self._branch_idx = np.array([names.index(name) for name, _ in pairs], dtype=int)
        self._branch_sign = np.array([sign for _, sign in pairs])

        # Use the configured virtual wrist and tip offsets for position. Use
        # actual MCP/IP joint centers for thumb direction: a point offset in
        # the distal frame would incorrectly make this depend on IP flexion.
        point_slots = [self.origin_indices[0], *self.task_indices, *self.link4_indices[1:]]
        self._frames = [self.computed_link_indices[i] for i in point_slots]
        self._frames += [self.robot.get_link_index(name) for name in (self.link3_names[0], self.link4_names[0])]
        self._offsets = np.vstack((self.computed_link_offsets[point_slots], np.zeros((2, 3))))
        self._dir_from = np.array([10, 6, 7, 8, 9])
        self._dir_to = np.array([11, 2, 3, 4, 5])

    def _compute_pinch_alpha(self, _keypoints):
        # Keep the standard verbose field for replay/evaluation tools.
        return np.zeros(self.num_fingers)

    def _targets(self, keypoints):
        kp = np.asarray(keypoints, dtype=float) * M_TO_CM
        if kp.shape != (21, 3):
            raise ValueError(f'Expected shape (21, 3), got {kp.shape}')
        wrist_tip = kp[self.MP_TIP_INDICES] - kp[0]
        tips = wrist_tip * self._scales.mean(axis=1, keepdims=True)
        tips[0] = wrist_tip[0] * self.thumb_tip_scale
        spans = np.diff(kp[self._landmarks[1:]], axis=1)
        spans[:, 0, self._lateral_axis] *= self._lateral_scale
        scaled = np.sum(spans * self._scales[1:, :, None], axis=1)
        # If an intermediate non-thumb landmark is missing, use wrist->tip.
        tips[1:] = np.where(np.isfinite(scaled).all(axis=1, keepdims=True), scaled, tips[1:])
        tips += self.target_offset * M_TO_CM
        pos_valid = np.isfinite(tips).all(axis=1)

        directions = kp[self.MP_TIP_INDICES] - kp[self.MP_DIP_INDICES]
        directions[0] = kp[3] - kp[2]  # MCP->IP, never IP->tip for the thumb
        lengths = np.linalg.norm(directions, axis=1)
        valid = np.isfinite(lengths) & (lengths > 0.3)
        units = np.zeros_like(directions)
        units[valid] = directions[valid] / lengths[valid, None]
        # Fade the direction term from 3 to 10 mm; a missing/degenerate
        # proximal segment falls back to thumb tip position alone.
        confidence = np.zeros(5)
        confidence[valid] = np.clip((lengths[valid] - 0.3) / 0.7, 0., 1.)
        return tips, pos_valid, units, confidence

    def _loss_and_grad(self, qpos, targets, previous):
        tips, pos_valid, directions, confidence = targets
        pts = self.robot.compute_points_batch(qpos, self._frames, self._offsets) * M_TO_CM
        jac = self.robot.compute_all_jacobians_batch_with_offsets(qpos, self._frames, self._offsets) * M_TO_CM

        def residual_term(error, jacobian, weight, delta, slack=0.):
            distances = np.linalg.norm(error, axis=1)
            active = np.maximum(distances - slack, 0.)
            coeff = weight * huber_loss_grad_np(active, delta) / np.maximum(distances, 1e-12)
            loss = np.sum(weight * huber_loss_np(active, delta))
            grad = np.einsum('f,fc,fcj->j', coeff, error, jacobian)
            return loss, grad

        loss, grad = residual_term(
            (pts[1:6] - pts[0] - tips)[pos_valid],
            (jac[1:6] - jac[0])[pos_valid], self.w_pos, self.huber_delta,
        )
        robot_dirs = pts[self._dir_to] - pts[self._dir_from]
        lengths = np.linalg.norm(robot_dirs, axis=1)
        active = (confidence * self.w_dir > 0.) & (lengths > 1e-8)
        unit = robot_dirs[active] / lengths[active, None]
        dir_jac = (jac[self._dir_to] - jac[self._dir_from])[active]
        normalized_jac = (
            (np.eye(3) - unit[:, :, None] * unit[:, None, :]) @ dir_jac
        ) / lengths[active, None, None]
        dir_loss, dir_grad = residual_term(
            unit - directions[active], normalized_jac,
            (confidence * self.w_dir)[active], self.huber_delta_dir, self._dir_slack[active],
        )
        loss += dir_loss
        grad += dir_grad

        wrong_side = np.minimum(0., qpos[self._branch_idx] * self._branch_sign)
        loss += self._branch_weight * (wrong_side @ wrong_side)
        grad[self._branch_idx] += 2 * self._branch_weight * wrong_side * self._branch_sign
        if previous is not None:
            diff = qpos - previous
            loss += self.norm_delta * (diff @ diff)
            grad += 2 * self.norm_delta * diff
        return float(loss), grad

    def solve(self, mediapipe_keypoints, last_qpos=None):
        targets = self._targets(mediapipe_keypoints)
        previous = self._get_reg_qpos(last_qpos)
        seed = self._get_init_qpos(last_qpos)

        def objective(x, gradient):
            loss, full_gradient = self._loss_and_grad(self.expand_to_full_qpos(x), targets, previous)
            if gradient.size:
                gradient[:] = self.map_gradient_to_independent(full_gradient)
            return loss

        # If no usable targets (or SLSQP fails), hold the bounded warm start;
        # the first frame's warm start is the configured robot neutral pose.
        result = seed
        if targets[1].any() or targets[3].any():
            self.opt.set_min_objective(objective)
            try:
                candidate = self.opt.optimize(seed.copy())
                if np.isfinite(candidate).all():
                    result = np.clip(candidate, self.opt.get_lower_bounds(), self.opt.get_upper_bounds())
            except (RuntimeError, nlopt.RoundoffLimited):
                pass
        self.last_qpos = self.expand_to_full_qpos(result)
        return self.last_qpos.astype(np.float32)

    def compute_cost(self, qpos, mediapipe_keypoints):
        # As in Retargeter verbose, report the fit without temporal regularization.
        return self._loss_and_grad(qpos, self._targets(mediapipe_keypoints), None)[0]


class _ThumbGuidedRetargeter(Retargeter):
    def __init__(self, config):
        # Keep the inherited preprocessing, filter, verbose and reset methods;
        # replace only the constructor wiring, avoiding the core registry.
        self.config = deepcopy(config)
        self.hand_side = self.config.get('optimizer', {}).get('hand_side', 'right').lower()
        robot = self.config.setdefault('robot', {})
        if robot.setdefault('type', 'sharpa_hand') != 'sharpa_hand' or robot.get('num_fingers', 5) != 5:
            raise ValueError('Trial C requires a five-finger Sharpa hand')
        self.optimizer = _ThumbGuidedOptimizer(self.config)
        opts = self.config.get('retarget', {})
        self.lp_filter = LPFilter(opts.get('lp_alpha', 0.2))
        self.rotation_xyz = _resolve_hand_side_config(opts.get('mediapipe_rotation', {}), self.hand_side)
        self._thumb_positive_curve = None  # Compare IK, not Pico's post-filter J1 boost.


def build_retargeter(config: dict) -> Retargeter:
    """Build trial C from the current config without modifying the caller's dict.

    Optional overrides under retarget.thumb_guided_trial: thumb_tip_scale,
    w_thumb_prox_dir, thumb_prox_slack_deg, w_thumb_branch. Hand side comes
    from optimizer.hand_side (default right). All legacy pinch/FullHandVec,
    thumb posture/opening/sign and positive J1 curve settings are ignored.
    """
    return _ThumbGuidedRetargeter(config)
