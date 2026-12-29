"""Key-vector-based retargeting optimizer.

Reference: dex-retargeting VectorOptimizer, released with AnyTeleop
(Qin et al., RSS 2023, arXiv:2307.04577)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base_optimizer import BaseOptimizer
from .utils import M_TO_CM, TimingStats, huber_loss_np, huber_loss_grad_np

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# Base capsule radii (meters) for the finger self-collision constraint,
# measured from the finger meshes (radius ~ p50 of the mesh cross-section).
# ``inflation`` (meters) is added to each radius on top of these.
SELF_COLLISION_BASE_RADII = {
    'revo3_hand': {'thumb': 0.010, 'finger': 0.009},
    'sharpa_hand': {'thumb': 0.009, 'finger': 0.008},
}
SELF_COLLISION_DEFAULT_RADIUS = 0.008
# Fixed extra margin (meters) on every capsule radius; kept in the YAML as
# ``inflation`` (default 0.5 mm) but not exposed as a CLI / viewer parameter.
SELF_COLLISION_DEFAULT_INFLATION = 0.0005
# Self-collision only considers the four non-thumb fingers, each with two
# capsules (link1->link3, link3->link4); the tip (DIP) joint does not take part.
SELF_COLLISION_FINGER_NAMES = ("index", "middle", "ring", "pinky")
SELF_COLLISION_SEGMENTS_PER_FINGER = 2
SELF_COLLISION_KEYS = {'enabled', 'weight', 'inflation', 'thumb_radius', 'finger_radius', 'radii'}


def _segment_segment_closest(p1, q1, p2, q2):
    """Closest points between segments p1-q1 and p2-q2, vectorized.

    Args:
        p1, q1, p2, q2: (P, 3) segment endpoints.

    Returns:
        (s, t, c1, c2, d): segment parameters (P,), closest points (P, 3) and
        distance (P,).  ``c1 = p1 + s*(q1-p1)``, ``c2 = p2 + t*(q2-p2)``.
    """
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum('pk,pk->p', d1, d1)
    e = np.einsum('pk,pk->p', d2, d2)
    b = np.einsum('pk,pk->p', d1, d2)
    c = np.einsum('pk,pk->p', d1, r)
    f = np.einsum('pk,pk->p', d2, r)
    eps = 1e-12
    a_safe = np.maximum(a, eps)
    e_safe = np.maximum(e, eps)
    denom = a * e - b * b
    interior = denom > eps * a_safe * e_safe
    s = np.where(
        interior,
        np.clip((b * f - c * e) / np.where(interior, denom, 1.0), 0.0, 1.0),
        0.0,
    )
    t = np.clip((b * s + f) / e_safe, 0.0, 1.0)
    below = t <= 0.0
    above = t >= 1.0
    s = np.where(below, np.clip(-c / a_safe, 0.0, 1.0),
                 np.where(above, np.clip((b - c) / a_safe, 0.0, 1.0), s))
    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    d = np.linalg.norm(c1 - c2, axis=1)
    return s, t, c1, c2, d


def _finger_of(kp: int) -> Optional[str]:
    """Finger owning a MediaPipe keypoint (None for the wrist)."""
    kp = int(kp)
    return FINGER_NAMES[(kp - 1) // 4] if 1 <= kp <= 20 else None


class KeyVectorOptimizer(BaseOptimizer):
    """Key-vector-based retargeting optimizer.

    Reimplementation of the classic dex-retargeting VectorOptimizer: each key
    vector is an (origin_link, task_link) pair on the robot, matched to a
    (origin_kp, task_kp) MediaPipe keypoint pair, and scaled by a global
    factor, optionally overridden per finger.

    Loss:
        L(q) = (1/N) * Σᵢ Huber(‖[FK(task_i)-FK(origin_i)] - sᵢ*(mp[task_kp_i]-mp[origin_kp_i])‖)
             + norm_delta * ‖q - q_prev‖²
             + w_contact * alpha_partner * ‖FK(thumb_tip) - FK(partner_tip)‖²   (optional, see retarget.contact)
             + w_self_collision * Σ max(r_i + r_j + 2*inflation - d_ij, 0)²     (optional, see retarget.self_collision)

    Config:
        - retarget.scaling_factor: global scale applied to every human vector
          (default 1.0). E.g. a robot hand 1.2x larger than a human hand uses 1.2.
        - retarget.finger_scaling (optional): per-finger constant scale, e.g.
          ``{thumb: 1.3, index: 1.1, ...}``. A vector belongs to the finger of
          its task_kp (1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring,
          17-20 pinky). Fingers not listed fall back to scaling_factor; if
          scaling_factor is omitted, every finger used by key_vectors must be
          listed.
        - retarget.finger_linear_scaling (optional): per-finger linear vector
          multiplier ``{thumb: {k: 0.0, b: 1.0}, ...}`` (absolute values,
          overriding finger_scaling for the listed fingers). The multiplier
          grows linearly with the human vector length ``L`` (meters):
          ``multiplier = k * L + b`` (``k`` in 1/m, ``b`` dimensionless), and
          the target vector keeps the human direction with length
          ``L * (k * L + b)`` (negative multipliers are clamped to 0). A
          constant scale is ``k = 0, b = scale``. Fingers not listed fall
          back to finger_scaling / scaling_factor.
        - retarget.target_offset: target translation in optimizer coordinates
          (meters, default zero). Wrist-anchored vectors include the offset;
          finger-to-finger vectors remain unchanged.
        - retarget.key_vectors (required), each entry:
            - origin: robot origin link name
            - task:   robot task link name
            - origin_kp: MediaPipe origin keypoint index
            - task_kp:   MediaPipe task keypoint index
        - retarget.flexion_share (optional): penalize a PIP or DIP angle below
          its configured share of the finger's total MCP+PIP+DIP flexion.
          Neutral extension has zero cost; this is not a minimum joint angle.
        - retarget.joint_prior (optional): soft quadratic prior keeping listed
          joints near a target angle, ``weight * sum((q - target)^2)`` (angles
          in radians).  Shape:
              joint_prior:
                weight: 20.0          # rad^-2
                target_deg: 0.0       # optional, default 0
                joints: ['{side}_index_MPR_joint', ...]
          Used e.g. to keep an under-constrained finger roll/abduction joint
          (Revo3 MPR, Sharpa MCP_AA) from jumping between mirror branches when
          only wrist->tip vectors are given.
        - retarget.w_contact / retarget.contact (optional): pinch contact loss.
          Mirrors AdaptiveOptimizerAnalytical's pinch alpha + contact term so a
          pinch is not just "both tips near their target" but the thumb and the
          closest finger are explicitly pulled together once they are within
          ``d2`` of each other. Only the single closest non-thumb finger
          contributes at a time (same one-contact-at-a-time design as
          adaptive). Config shape:
              contact:
                thumb_tip_link: <robot link at the thumb tip>
                thumb_tip_kp:   <MediaPipe thumb tip index, usually 4>
                thumb_tip_offset: [x, y, z]   # optional, local offset (meters)
                fingers:
                  - {tip_link: <robot link>, tip_kp: <MediaPipe index>,
                     tip_offset: [x, y, z], d1: 2.0, d2: 4.0}
                  - ...
          d1/d2 are in cm: alpha ramps from 0 at distance d2 to 1 at distance d1.
          tip_offset (optional, default zero) places the contact point at a
          local offset from the link frame -- e.g. the GEORT distal link
          frames used by linker_l20 sit at the DIP/IP joint, not the visible
          fingertip surface, so the same offsets BaseOptimizer uses for
          tip_links (see ROBOT_CONFIGS['linker_l20']['tip_offsets']) should be
          repeated here for a physically accurate pinch.
        - retarget.self_collision (optional): capsule self-collision among the
          four non-thumb fingers. Each of index/middle/ring/pinky is two
          capsules (link1->link3, link3->link4; the tip/DIP segment is
          excluded); every pair of segments of different fingers is penalized
          as ``weight * max(r_i + r_j + 2*inflation - d, 0)^2`` (cm). Shape:
              self_collision:
                enabled: true
                weight: 50.0          # cm^-2
                inflation: 0.0005     # meters added to every capsule radius
                finger_radius: 0.009  # optional, meters
                radii: {index: 0.009, middle: 0.009, ...}  # optional per finger
          The capsule endpoints are registered as FK points only when the
          section is present; see ``set_self_collision`` for live updates.
    """

    def __init__(self, config: dict):
        super().__init__(config)

        self._timing = TimingStats()
        self._enable_timing = True

        retarget_config = config.get('retarget', {})
        robot_config = config.get('robot', {})
        robot_type = robot_config.get('type', 'shadow_hand')
        self._robot_type = robot_type

        self._thumb_lateral_preference = None
        self._thumb_lateral_gate = 0.0
        self.set_thumb_lateral_preference(retarget_config.get('thumb_lateral_root_share'))
        self._thumb_ip_cap = None
        self._thumb_ip_cap_index = None
        self.set_thumb_ip_cap_preference(retarget_config.get('thumb_ip_cap'))

        flexion = retarget_config.get('flexion_share', {})
        self._flex_weight = float(flexion.get('weight', 0.0))
        self._flex_joints = np.empty((0, 3), dtype=int)
        if not np.isfinite(self._flex_weight) or self._flex_weight < 0:
            raise ValueError('flexion_share.weight must be finite and non-negative')
        if self._flex_weight:
            self._flex_shares = np.asarray(flexion['shares'], dtype=np.float64)
            if (self._flex_shares.shape != (2,) or not np.isfinite(self._flex_shares).all()
                    or (self._flex_shares <= 0).any() or self._flex_shares.sum() > 1):
                raise ValueError('flexion_share.shares must be two positive values summing to at most one')
            index = {name: i for i, name in enumerate(self.robot.dof_joint_names)}
            chains = flexion.get('chains', [])
            if not chains or any(len(chain) != 3 or len(set(chain)) != 3 for chain in chains):
                raise ValueError('flexion_share.chains must list distinct [MCP, PIP, DIP] names per finger')
            try:
                self._flex_joints = np.array([
                    [index[name.format(side=self.hand_side)] for name in chain] for chain in chains
                ], dtype=int)
            except KeyError as exc:
                raise ValueError(f'unknown flexion_share joint: {exc}') from exc

        prior_cfg = retarget_config.get('joint_prior') or []
        if isinstance(prior_cfg, dict):
            prior_cfg = [prior_cfg]
        self._prior_groups = []
        joint_index = {name: i for i, name in enumerate(self.robot.dof_joint_names)}
        for prior in prior_cfg:
            weight = float(prior.get('weight', 0.0))
            target = float(np.deg2rad(float(prior.get('target_deg', 0.0))))
            if not np.isfinite([weight, target]).all() or weight < 0:
                raise ValueError('joint_prior.weight must be finite and non-negative and target_deg finite')
            if not weight:
                continue
            try:
                joints = np.array(
                    [joint_index[str(name).format(side=self.hand_side)] for name in prior.get('joints', [])],
                    dtype=int,
                )
            except KeyError as exc:
                raise ValueError(f'unknown joint_prior joint: {exc}') from exc
            if joints.size == 0:
                raise ValueError('joint_prior.joints must list at least one joint')
            self._prior_groups.append((weight, target, joints))

        kv_config = retarget_config.get('key_vectors')
        if not kv_config:
            raise ValueError(
                "retarget.key_vectors is required for KeyVectorOptimizer. "
                "Define a list of {origin, task, origin_kp, task_kp} entries."
            )

        origin_names_raw = [kv['origin'] for kv in kv_config]
        task_names_raw   = [kv['task']   for kv in kv_config]

        # Apply same left-hand name replacement as BaseOptimizer
        if robot_type == 'shadow_hand' and self.hand_side == 'left':
            def _replace(name):
                return name.replace('rh_', 'lh_')
            origin_names = [_replace(n) for n in origin_names_raw]
            task_names   = [_replace(n) for n in task_names_raw]
        elif robot_type == 'unitree_dex5_hand' and self.hand_side == 'left':
            def _replace(name):
                if name == 'base_link00':
                    return 'base_link00L'
                return f"{name[:-1]}L" if name.endswith('R') else name
            origin_names = [_replace(n) for n in origin_names_raw]
            task_names   = [_replace(n) for n in task_names_raw]
        elif robot_type in ('linker_l20', 'sharpa_hand', 'gaia_hand20', 'revo3_hand') and self.hand_side == 'left':
            def _replace(name):
                return name.replace('right_', 'left_')
            origin_names = [_replace(n) for n in origin_names_raw]
            task_names   = [_replace(n) for n in task_names_raw]
        elif robot_type == 'inspire_hand' and self.hand_side == 'left':
            def _replace(name):
                return name.replace('right_', 'left_')
            origin_names = [_replace(n) for n in origin_names_raw]
            task_names   = [_replace(n) for n in task_names_raw]
        else:
            origin_names = origin_names_raw
            task_names   = task_names_raw

        # Deduplicate points by (frame name, local offset). A link referenced
        # by multiple vectors (e.g. the robot palm/wrist as every vector's
        # origin) is only resolved once for FK/Jacobian computation. The same
        # link name with a different offset (e.g. a contact point placed at
        # the fingertip surface instead of the link origin) is a distinct
        # point. Key vectors use the virtual wrist offset for origin_link;
        # optional contact points (below) have their own local offsets.
        point_names = []
        point_offsets = []
        point_indices = {}

        def add_point(name: str, offset=None) -> int:
            off = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
            key = (name, *off.tolist())
            if key not in point_indices:
                point_indices[key] = len(point_names)
                point_names.append(name)
                point_offsets.append(off)
            return point_indices[key]

        def add_vector_point(name: str) -> int:
            offset = self.origin_offset if name == self.origin_link_name else None
            return add_point(name, offset)

        self._kv_origin_indices = np.asarray(
            [add_vector_point(name) for name in origin_names], dtype=int,
        )
        self._kv_task_indices = np.asarray(
            [add_vector_point(name) for name in task_names], dtype=int,
        )

        self._origin_kp_indices = np.array([kv['origin_kp'] for kv in kv_config], dtype=int)
        self._task_kp_indices   = np.array([kv['task_kp']   for kv in kv_config], dtype=int)
        self.num_vectors        = len(kv_config)
        self.finger_scaling     = {
            name: float(value)
            for name, value in (retarget_config.get('finger_scaling') or {}).items()
        }
        self.finger_linear_scaling = self._read_finger_linear_scaling(
            retarget_config.get('finger_linear_scaling')
        )
        unknown = set(self.finger_scaling) - set(FINGER_NAMES)
        if unknown:
            raise ValueError(
                f"retarget.finger_scaling has unknown fingers {sorted(unknown)}; "
                f"expected a subset of {list(FINGER_NAMES)}"
            )
        # With per-finger overrides alone, every used finger must be listed: a
        # silent 1.0 fallback for a forgotten finger is hard to notice.
        has_global = 'scaling_factor' in retarget_config or not (
            self.finger_scaling or self.finger_linear_scaling
        )
        self.scaling_factor     = float(retarget_config.get('scaling_factor', 1.0))
        if not has_global:
            missing = sorted(
                {_finger_of(kp) or 'wrist' for kp in self._task_kp_indices}
                - set(self.finger_scaling) - set(self.finger_linear_scaling),
                key=lambda name: (FINGER_NAMES + ('wrist',)).index(name),
            )
            if missing:
                raise ValueError(
                    f"retarget.finger_scaling/finger_linear_scaling is missing {missing}; "
                    "list every finger used by key_vectors or set retarget.scaling_factor "
                    "as the fallback"
                )
        self.set_vector_scaling(self.scaling_factor, self.finger_scaling, self.finger_linear_scaling)
        self._target_offset_weights = np.array([
            int(origin == self.origin_link_name) - int(task == self.origin_link_name)
            for origin, task in zip(origin_names, task_names)
        ], dtype=np.float64)

        # Optional pinch contact loss (disabled unless retarget.contact is set).
        self.w_contact = float(retarget_config.get('w_contact', 0.0))
        contact_config = retarget_config.get('contact')
        self._has_contact = bool(contact_config) and self.w_contact > 0.0
        if self._has_contact:
            thumb_link = contact_config['thumb_tip_link']
            if robot_type in ('linker_l20', 'sharpa_hand', 'gaia_hand20', 'inspire_hand', 'revo3_hand') and self.hand_side == 'left':
                thumb_link = thumb_link.replace('right_', 'left_')
            elif robot_type == 'shadow_hand' and self.hand_side == 'left':
                thumb_link = thumb_link.replace('rh_', 'lh_')
            elif robot_type == 'unitree_dex5_hand' and self.hand_side == 'left':
                thumb_link = (
                    'base_link00L' if thumb_link == 'base_link00'
                    else (f"{thumb_link[:-1]}L" if thumb_link.endswith('R') else thumb_link)
                )
            self._contact_thumb_kp = int(contact_config['thumb_tip_kp'])
            thumb_offset = contact_config.get('thumb_tip_offset')
            self._contact_thumb_link_idx = add_point(thumb_link, thumb_offset)

            finger_cfgs = contact_config.get('fingers', [])
            if not finger_cfgs:
                raise ValueError(
                    "retarget.contact.fingers must list at least one "
                    "{tip_link, tip_kp, d1, d2} entry"
                )
            finger_links = [f['tip_link'] for f in finger_cfgs]
            if robot_type in ('linker_l20', 'sharpa_hand', 'gaia_hand20', 'inspire_hand', 'revo3_hand') and self.hand_side == 'left':
                finger_links = [n.replace('right_', 'left_') for n in finger_links]
            elif robot_type == 'shadow_hand' and self.hand_side == 'left':
                finger_links = [n.replace('rh_', 'lh_') for n in finger_links]
            elif robot_type == 'unitree_dex5_hand' and self.hand_side == 'left':
                def _replace_suffix(name):
                    if name == 'base_link00':
                        return 'base_link00L'
                    return f"{name[:-1]}L" if name.endswith('R') else name
                finger_links = [_replace_suffix(n) for n in finger_links]

            self._contact_finger_link_indices = np.asarray(
                [
                    add_point(n, f.get('tip_offset'))
                    for n, f in zip(finger_links, finger_cfgs)
                ],
                dtype=int,
            )
            self._contact_finger_kp = np.array([int(f['tip_kp']) for f in finger_cfgs], dtype=int)
            self._contact_d1 = np.array([float(f.get('d1', 2.0)) for f in finger_cfgs], dtype=np.float64)
            self._contact_d2 = np.array([float(f.get('d2', 4.0)) for f in finger_cfgs], dtype=np.float64)

        # add_point calls above (key_vectors + optional contact points) are
        # all done; finalize the unique-link bookkeeping used for FK/Jacobian.
        self._point_names = point_names
        self._point_offsets = point_offsets
        self._point_index_map = point_indices
        self._sc_built = False
        self._sc_enabled = False
        self._sc_weight = 0.0
        self._sc_inflation = 0.0
        self._sc_seg_a = np.zeros(0, dtype=int)
        self._sc_seg_b = np.zeros(0, dtype=int)
        self._sc_seg_finger = np.zeros(0, dtype=int)
        self._sc_seg_local = np.zeros(0, dtype=int)
        self._sc_seg_radius = np.zeros(0, dtype=np.float64)
        self._sc_pair_a = np.zeros(0, dtype=int)
        self._sc_pair_b = np.zeros(0, dtype=int)
        self._sc_pair_base_radius = np.zeros(0, dtype=np.float64)  # cm (sum of radii)
        self._sc_pair_radius_sum = np.zeros(0, dtype=np.float64)   # cm
        self._self_collision = None
        defaults = SELF_COLLISION_BASE_RADII.get(robot_type, {})
        self._sc_default_radius = {
            name: float(defaults.get('thumb' if name == 'thumb' else 'finger',
                                     SELF_COLLISION_DEFAULT_RADIUS))
            for name in FINGER_NAMES
        }
        # Self-collision geometry (capsule endpoints) is only registered when
        # the config has a self_collision section, so existing configs are
        # unaffected. set_self_collision() can also build it later.
        if retarget_config.get('self_collision') is not None:
            self.set_self_collision(retarget_config['self_collision'])
        self._finalize_points()

    def _finalize_points(self):
        self._kv_computed_link_names = self._point_names
        self._kv_computed_link_indices = [
            self.robot.get_link_index(name) for name in self._point_names
        ]
        self._kv_computed_link_offsets = np.asarray(self._point_offsets, dtype=np.float64)

    # ------------------------------------------------------------------
    # Capsule self-collision (optional)
    # ------------------------------------------------------------------

    def _build_self_collision_geometry(self):
        """Register capsule endpoints (2 segments per non-thumb finger).

        Only the four fingers (index, middle, ring, pinky) take part; the
        thumb is excluded.  Each finger is a chain of two capsules:
        link1 -> link3 (proximal) and link3 -> link4 (middle), using the
        per-link offsets from BaseOptimizer.  The distal segment
        (link4 -> tip) is not used, so the tip (DIP) joint does not
        contribute.  Collision pairs are all segment pairs of different
        fingers (adjacent segments are never paired, and with two segments
        per finger there are no non-adjacent same-finger pairs).
        """
        index_of = self._point_index_map

        def add_segment_endpoint(name, offset):
            key = (name, *np.asarray(offset, dtype=np.float64).tolist())
            if key not in index_of:
                index_of[key] = len(self._point_names)
                self._point_names.append(name)
                self._point_offsets.append(np.asarray(offset, dtype=np.float64).copy())
            return index_of[key]

        num_fingers = min(
            self.num_fingers, len(self.link1_names), len(self.link3_names),
            len(self.link4_names), len(FINGER_NAMES),
        )
        zero = np.zeros(3, dtype=np.float64)
        seg_a, seg_b, seg_finger, seg_local = [], [], [], []
        for finger_idx in range(num_fingers):
            if FINGER_NAMES[finger_idx] not in SELF_COLLISION_FINGER_NAMES:
                continue
            endpoints = [
                add_segment_endpoint(self.link1_names[finger_idx], zero),
                add_segment_endpoint(self.link3_names[finger_idx], self.link3_offsets[finger_idx]),
                add_segment_endpoint(self.link4_names[finger_idx], self.link4_offsets[finger_idx]),
            ]
            for local in range(SELF_COLLISION_SEGMENTS_PER_FINGER):
                seg_a.append(endpoints[local])
                seg_b.append(endpoints[local + 1])
                seg_finger.append(finger_idx)
                seg_local.append(local)
        seg_a = np.asarray(seg_a, dtype=int)
        seg_b = np.asarray(seg_b, dtype=int)
        seg_finger = np.asarray(seg_finger, dtype=int)
        seg_local = np.asarray(seg_local, dtype=int)

        pair_a, pair_b = [], []
        for i in range(len(seg_a)):
            for j in range(i + 1, len(seg_a)):
                if seg_finger[i] != seg_finger[j]:
                    pair_a.append(i)
                    pair_b.append(j)
        pair_a = np.asarray(pair_a, dtype=int)
        pair_b = np.asarray(pair_b, dtype=int)

        self._sc_seg_a = seg_a
        self._sc_seg_b = seg_b
        self._sc_seg_finger = seg_finger
        self._sc_seg_local = seg_local
        self._sc_seg_radius = np.array(
            [self._sc_default_radius[FINGER_NAMES[int(f)]] for f in seg_finger],
            dtype=np.float64,
        )
        self._sc_pair_a = pair_a
        self._sc_pair_b = pair_b
        self._sc_pair_base_radius = np.zeros(len(pair_a), dtype=np.float64)
        self._sc_pair_radius_sum = np.zeros(len(pair_a), dtype=np.float64)
        self._sc_built = True

    @staticmethod
    def _parse_self_collision(value):
        """Validate ``retarget.self_collision`` and return normalized values."""
        if not isinstance(value, dict):
            raise ValueError('self_collision must be an object')
        unknown = set(value) - SELF_COLLISION_KEYS
        if unknown:
            raise ValueError(f'self_collision has unknown keys {sorted(unknown)}')
        enabled = bool(value.get('enabled', False))
        weight = float(value.get('weight', 50.0))
        inflation = float(value.get('inflation', SELF_COLLISION_DEFAULT_INFLATION))
        if not np.isfinite([weight, inflation]).all():
            raise ValueError('self_collision.weight and inflation must be finite')
        if weight < 0.0 or inflation < 0.0 or inflation > 0.05:
            raise ValueError('self_collision requires weight >= 0 and inflation in [0, 0.05] meters')
        radii = {}
        for key, finger in (('thumb_radius', 'thumb'), ('finger_radius', None)):
            if key in value and value[key] is not None:
                radius = float(value[key])
                if not np.isfinite(radius) or not 0.0 <= radius <= 0.05:
                    raise ValueError(f'self_collision.{key} must be in [0, 0.05] meters')
                if finger is None:
                    radii.update({name: radius for name in FINGER_NAMES[1:]})
                else:
                    radii[finger] = radius
        per_finger = value.get('radii')
        if per_finger is not None:
            if not isinstance(per_finger, dict):
                raise ValueError('self_collision.radii must be an object')
            unknown = set(per_finger) - set(FINGER_NAMES)
            if unknown:
                raise ValueError(f'self_collision.radii has unknown fingers {sorted(unknown)}')
            for name, radius in per_finger.items():
                radius = float(radius)
                if not np.isfinite(radius) or not 0.0 <= radius <= 0.05:
                    raise ValueError(f'self_collision.radii.{name} must be in [0, 0.05] meters')
                radii[name] = radius
        return {'enabled': enabled, 'weight': weight, 'inflation': inflation,
                'radii': radii}

    def set_self_collision(self, value):
        """Set the capsule self-collision constraint (``retarget.self_collision``).

        Only the four non-thumb fingers take part (the thumb is excluded);
        each is approximated by two capsules (link1->link3, link3->link4; the
        distal link4->tip segment and therefore the tip/DIP joint does not
        contribute) with base radius ``finger_radius`` (or
        ``radii: {index: .., middle: ..}``).  For every capsule pair of
        different fingers the penetration

            p = (r_i + r_j + 2 * inflation) - distance

        is penalized with ``weight * max(p, 0)^2`` in cm.  ``inflation``
        (meters, >= 0) is the extra margin added to every capsule radius,
        i.e. the effective gap between two fingers shrinks by 2*inflation.
        Disabled unless ``enabled`` is true.  The geometry is built on first
        use, so this may also be called on an optimizer whose config omitted
        ``self_collision``.
        """
        if value is None:
            self._sc_enabled = False
            self._self_collision = None
            return
        parsed = self._parse_self_collision(value)
        if not self._sc_built:
            self._build_self_collision_geometry()
            self._finalize_points()
        if parsed['radii']:
            for finger_idx, finger in enumerate(FINGER_NAMES):
                radius = parsed['radii'].get(finger)
                if radius is not None:
                    self._sc_seg_radius[self._sc_seg_finger == finger_idx] = radius
        self._sc_enabled = parsed['enabled']
        self._sc_weight = parsed['weight']
        self._sc_inflation = parsed['inflation']
        self._sc_pair_base_radius = (
            self._sc_seg_radius[self._sc_pair_a] + self._sc_seg_radius[self._sc_pair_b]
        ) * M_TO_CM
        self._sc_pair_radius_sum = self._sc_pair_base_radius + 2.0 * self._sc_inflation * M_TO_CM
        effective_radii = {}
        for finger_idx, finger in enumerate(FINGER_NAMES):
            mask = self._sc_seg_finger == finger_idx
            if mask.any():
                effective_radii[finger] = float(self._sc_seg_radius[mask][0])
        self._self_collision = {**parsed, 'effective_radii': effective_radii}

    def set_thumb_lateral_preference(self, value):
        """Set a soft preference for the thumb root joint to carry lateral motion.

        The pair defaults to SHARPA's CMC_FE (root) and MCP_AA (other), which
        both contribute to thumb lateral motion with opposite signs: positive
        CMC_FE corresponds to negative MCP_AA for the same lateral direction.
        ``root_joint`` / ``other_joint`` (optional, ``{side}`` placeholder)
        select another pair, e.g. Revo3's CMP (root) and CMR (other).
        ``root_share`` is the root joint's fraction of the lateral motion, so
        the residual vanishes at ``(1 - share) * root = -share * other``.
        ``other_sign`` (optional, +1 or -1, default +1) flips the sign of the
        other joint when both joints move the tip laterally in the same
        direction: with ``-1`` the residual is
        ``(1 - share) * root - share * other`` (e.g. Revo3 CMP and CMR).
        ``root_min_deg`` (optional) switches to hinge mode: while the gate is
        open, ``weight * gate * max(root_min - root, 0)^2`` keeps the root
        joint at or above that angle and leaves the other joint free. This is
        used for Revo3, where CMR is limited to >= 0 so the signed residual
        would suppress both CMP and CMR.
        """
        value = value or {}
        if not isinstance(value, dict):
            raise ValueError('thumb_lateral_root_share must be an object')
        enabled = bool(value.get('enabled', False))
        weight = float(value.get('weight', 0.0))
        root_share = float(value.get('root_share', 0.85))
        threshold = float(value.get('gate_threshold', 0.50))
        if not np.isfinite([weight, root_share, threshold]).all():
            raise ValueError('thumb_lateral_root_share values must be finite')
        if weight < 0.0 or not 0.5 <= root_share <= 1.0 or not 0.0 <= threshold <= 1.0:
            raise ValueError('thumb_lateral_root_share requires weight >= 0, root_share in [0.5, 1], gate_threshold in [0, 1]')
        other_sign = float(value.get('other_sign', 1.0))
        if other_sign not in (-1.0, 1.0):
            raise ValueError('thumb_lateral_root_share.other_sign must be +1 or -1')
        root_min_deg = value.get('root_min_deg')
        root_min_rad = None if root_min_deg is None else float(np.deg2rad(float(root_min_deg)))
        if root_min_rad is not None and (not np.isfinite(root_min_rad) or not 0.0 <= root_min_rad <= np.pi):
            raise ValueError('thumb_lateral_root_share.root_min_deg must be in [0, 180]')
        root_name = str(value.get('root_joint', '{side}_thumb_CMC_FE')).replace('{side}', self.hand_side)
        other_name = str(value.get('other_joint', '{side}_thumb_MCP_AA')).replace('{side}', self.hand_side)
        names = self.robot.dof_joint_names
        if enabled:
            try:
                root = names.index(root_name)
                other = names.index(other_name)
            except ValueError as exc:
                raise ValueError(
                    f'thumb lateral joints {root_name!r}/{other_name!r} are required'
                ) from exc
            self._thumb_lateral_indices = (root, other)
        else:
            # Disabled preferences are valid on any robot; only an enabled
            # preference needs the joints to exist.
            self._thumb_lateral_indices = None
        self._thumb_lateral_preference = {'enabled': enabled, 'weight': weight,
                                          'root_share': root_share, 'gate_threshold': threshold,
                                          'root_joint': root_name, 'other_joint': other_name,
                                          'other_sign': other_sign, 'root_min_rad': root_min_rad}

    def set_thumb_ip_cap_preference(self, value):
        """Set a soft cap on thumb IP flexion.

        Modes: ``no-cap`` (off), ``cap`` (use ``cap`` degrees) and
        ``strong-cap`` (use ``strong_cap`` degrees).  The excess
        ``max(IP - cap, 0)`` is penalized with ``weight * excess**2`` so the
        other thumb joints -- all free -- re-balance the wrist vectors; in
        practice the angle goes to MCP_FE.  ``weight`` defaults to 20 rad^-2.
        """
        if value is None:
            self._thumb_ip_cap = None
            self._thumb_ip_cap_index = None
            return
        if not isinstance(value, dict):
            raise ValueError('thumb_ip_cap must be an object')
        mode = str(value.get('mode', 'no-cap'))
        if mode not in ('no-cap', 'cap', 'strong-cap'):
            raise ValueError("thumb_ip_cap.mode must be 'no-cap', 'cap' or 'strong-cap'")
        cap = float(value.get('cap', 70.0))
        strong_cap = float(value.get('strong_cap', 60.0))
        weight = float(value.get('weight', 20.0))
        if not np.isfinite([cap, strong_cap, weight]).all():
            raise ValueError('thumb_ip_cap values must be finite')
        if not 0.0 <= cap <= 180.0 or not 0.0 <= strong_cap <= 180.0 or weight < 0.0:
            raise ValueError('thumb_ip_cap requires cap/strong_cap in [0, 180] and weight >= 0')
        names = self.robot.dof_joint_names
        max_deg = {'no-cap': None, 'cap': cap, 'strong-cap': strong_cap}[mode]
        joint_name = value.get('joint')
        if joint_name is None:
            joint_name = f'{self.hand_side}_thumb_IP'
        else:
            joint_name = str(joint_name).replace('{side}', self.hand_side)
        if max_deg is None:
            # no-cap needs no joint; keep it usable on robots with another IP name.
            ip = None
        else:
            try:
                ip = names.index(joint_name)
            except ValueError as exc:
                raise ValueError(f'thumb IP joint {joint_name!r} is required for thumb_ip_cap mode {mode!r}') from exc
        self._thumb_ip_cap = {'mode': mode, 'cap': cap, 'strong_cap': strong_cap, 'weight': weight,
                              'joint': joint_name,
                              'max_rad': None if max_deg is None else np.deg2rad(max_deg)}
        self._thumb_ip_cap_index = ip

    # ------------------------------------------------------------------
    # Target vector computation
    # ------------------------------------------------------------------

    @staticmethod
    def _read_finger_linear_scaling(value) -> dict:
        """Validate ``finger_linear_scaling``: {finger: {k (1/m), b}}."""
        if not value:
            return {}
        if not isinstance(value, dict):
            raise ValueError("retarget.finger_linear_scaling must be an object")
        unknown = set(value) - set(FINGER_NAMES)
        if unknown:
            raise ValueError(
                f"retarget.finger_linear_scaling has unknown fingers {sorted(unknown)}; "
                f"expected a subset of {list(FINGER_NAMES)}"
            )
        result = {}
        for name, entry in value.items():
            if not isinstance(entry, dict):
                raise ValueError(f"retarget.finger_linear_scaling.{name} must be an object")
            extra = set(entry) - {'k', 'b'}
            if extra:
                raise ValueError(f"retarget.finger_linear_scaling.{name} has unknown keys {sorted(extra)}")
            k = float(entry.get('k', 0.0))
            b = float(entry.get('b', 1.0))
            if not np.isfinite(k) or not np.isfinite(b):
                raise ValueError(
                    f"retarget.finger_linear_scaling.{name} needs finite k and b"
                )
            result[name] = {'k': k, 'b': b}
        return result

    def set_vector_scaling(self, scaling_factor: float, finger_scaling: dict,
                           finger_linear_scaling: Optional[dict] = None) -> None:
        """Update live vector targets using the same absolute overrides as YAML.

        For a finger in ``finger_linear_scaling`` the multiplier is
        ``k * |human_vector| + b`` (k in 1/m, b dimensionless), so the target
        length is ``|human_vector| * (k * |human_vector| + b)`` with the human
        direction unchanged. Other fingers use the constant ``finger_scaling``
        multiplier, falling back to ``scaling_factor``.
        """
        linear = self._read_finger_linear_scaling(finger_linear_scaling)
        unknown = set(finger_scaling) - set(FINGER_NAMES)
        if unknown:
            raise ValueError(f"unknown fingers in finger_scaling: {sorted(unknown)}")
        values = np.asarray(
            [scaling_factor, *finger_scaling.values(),
             *(v for entry in linear.values() for v in (entry['k'], entry['b']))],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("vector scales must be finite values")
        if scaling_factor <= 0 or any(v <= 0 for v in finger_scaling.values()):
            raise ValueError("vector scale multipliers must be positive")
        self.scaling_factor = float(scaling_factor)
        self.finger_scaling = {name: float(value) for name, value in finger_scaling.items()}
        self.finger_linear_scaling = linear
        vector_k, vector_b = [], []
        for kp in self._task_kp_indices:
            finger = _finger_of(kp)
            if finger in self.finger_linear_scaling:
                entry = self.finger_linear_scaling[finger]
                vector_k.append(entry['k'])
                vector_b.append(entry['b'])
            else:
                # Constant multiplier: k = 0, b = scale.
                vector_k.append(0.0)
                vector_b.append(self.finger_scaling.get(finger, self.scaling_factor))
        self.vector_k = np.asarray(vector_k, dtype=np.float64)
        self.vector_b = np.asarray(vector_b, dtype=np.float64)
        # Constant multiplier part; kept for callers that only inspect scales.
        self.vector_scales = self.vector_b.copy()

    def _compute_target_vectors(self, keypoints: np.ndarray) -> np.ndarray:
        """Compute scaled target vectors from MediaPipe keypoints.

        Each target keeps its human direction; the multiplier is
        ``vector_k * |human_vector| + vector_b`` (k in 1/m, b dimensionless),
        clamped at 0, so the target length is ``|human_vector| * multiplier``.

        Args:
            keypoints: (21, 3) MediaPipe keypoints in wrist frame (meters)

        Returns:
            (N, 3) target vectors in cm
        """
        origin_kp = keypoints[self._origin_kp_indices]  # (N, 3)
        task_kp   = keypoints[self._task_kp_indices]    # (N, 3)
        raw = task_kp - origin_kp
        length = np.linalg.norm(raw, axis=1)
        multiplier = np.maximum(self.vector_k * length + self.vector_b, 0.0)
        vecs = raw * multiplier[:, None] * M_TO_CM
        vecs += self._target_offset_weights[:, None] * (self.target_offset * M_TO_CM)
        return vecs.astype(np.float64)

    def _set_thumb_lateral_gate(self, keypoints: np.ndarray) -> None:
        if self._thumb_lateral_preference and self._thumb_lateral_preference['enabled']:
            # Thumb tip position along the palm axis (index MCP -> pinky MCP),
            # measured from the index MCP in palm widths.  It is ~0.3 at rest
            # on the radial side and rises to ~0.7 when the thumb reaches across
            # the palm; the gate opens once it passes the threshold (palm midline).
            index_mcp, pinky_mcp = keypoints[5], keypoints[17]
            palm_axis = pinky_mcp - index_mcp
            palm_width = np.linalg.norm(palm_axis)
            if palm_width > 1e-8:
                palm_axis /= palm_width
                lateral = float(np.dot(keypoints[4] - index_mcp, palm_axis) / palm_width)
                threshold = self._thumb_lateral_preference['gate_threshold']
                self._thumb_lateral_gate = float(np.clip(
                    (lateral - threshold) / max(1.0 - threshold, 1e-8), 0.0, 1.0
                ))
                return
        self._thumb_lateral_gate = 0.0

    # ------------------------------------------------------------------
    # Pinch contact (optional)
    # ------------------------------------------------------------------

    def _compute_contact_alpha(self, keypoints: np.ndarray) -> tuple[int, float]:
        """Pick the single closest non-thumb finger and its pinch alpha.

        Mirrors AdaptiveOptimizerAnalytical._compute_pinch_alpha: alpha ramps
        from 0 at distance ``d2`` to 1 at distance ``d1`` (cm), and only the
        finger closest to the thumb contributes -- mimicking a human pinch,
        which only ever touches one finger to the thumb at a time.

        Returns:
            (finger_index, alpha) where finger_index indexes into
            ``self._contact_finger_link_indices`` / ``_contact_finger_kp``.
        """
        thumb_tip = keypoints[self._contact_thumb_kp]
        finger_tips = keypoints[self._contact_finger_kp]
        distances = np.linalg.norm(finger_tips - thumb_tip, axis=1) * M_TO_CM
        alphas = np.clip(
            (self._contact_d2 - distances) / (self._contact_d2 - self._contact_d1 + 1e-8),
            0.0, 1.0,
        )
        partner = int(np.argmax(alphas))
        return partner, float(alphas[partner])

    # ------------------------------------------------------------------
    # Capsule self-collision loss
    # ------------------------------------------------------------------

    def _self_collision_term(
        self,
        positions: np.ndarray,
        Js: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Squared penetration loss of capsule pairs and its gradient.

        Args:
            positions: (num_points, 3) FK positions in cm.
            Js: (num_points, 3, nq) Jacobians in cm (same units as positions).

        Returns:
            (loss, grad) with grad of shape (nq,) in the units of ``qpos``.
        """
        seg_a = self._sc_seg_a[self._sc_pair_a]
        seg_b = self._sc_seg_b[self._sc_pair_a]
        seg_c = self._sc_seg_a[self._sc_pair_b]
        seg_d = self._sc_seg_b[self._sc_pair_b]
        s, t, c1, c2, dist = _segment_segment_closest(
            positions[seg_a], positions[seg_b], positions[seg_c], positions[seg_d],
        )
        penetration = self._sc_pair_radius_sum - dist
        active = penetration > 0.0
        grad = np.zeros(self.num_joints, dtype=np.float64)
        if not np.any(active):
            return 0.0, grad

        pen = penetration[active]
        weight = self._sc_weight
        loss = weight * float(np.sum(pen ** 2))
        # Envelope theorem: at the closest points the derivative of the
        # distance w.r.t. joints only comes from moving c1 and c2, so
        # d(distance)/dq = u @ (Jc1 - Jc2) with u = (c1 - c2) / dist.
        u = (c1[active] - c2[active]) / np.maximum(dist[active], 1e-9)[:, None]
        gu = (2.0 * weight * pen)[:, None] * u  # (A, 3)
        sa, sb = s[active], t[active]
        a_idx, b_idx = seg_a[active], seg_b[active]
        c_idx, d_idx = seg_c[active], seg_d[active]
        # grad += sum_pairs gu @ (Jc2 - Jc1), with Jc1 = (1-s)Ja + sJb and
        # Jc2 = (1-t)Jc + tJd.  Jc1/Jc2 are dense (nq,) vectors, so the pair
        # contributions simply add up.
        jc1 = (1.0 - sa)[:, None, None] * Js[a_idx] + sa[:, None, None] * Js[b_idx]
        jc2 = (1.0 - sb)[:, None, None] * Js[c_idx] + sb[:, None, None] * Js[d_idx]
        grad += np.einsum('pk,pkj->j', gu, jc2 - jc1)
        return loss, grad

    # ------------------------------------------------------------------
    # Loss and analytical gradient
    # ------------------------------------------------------------------

    def _loss_and_grad(
        self,
        qpos: np.ndarray,
        target_vectors: np.ndarray,
        last_qpos: Optional[np.ndarray],
        contact: Optional[tuple[int, float]] = None,
    ) -> tuple[float, np.ndarray]:
        """Compute loss and analytical gradient.

        Args:
            qpos: (num_joints,) full joint positions
            target_vectors: (N, 3) scaled target vectors in cm
            last_qpos: (num_joints,) previous qpos for regularization, or None
            contact: optional (finger_index, alpha) from
                ``_compute_contact_alpha``, enabling the pinch contact term.

        Returns:
            (loss, full_grad) where full_grad has shape (num_joints,)
        """
        qpos = np.asarray(qpos, dtype=np.float64)

        # FK: world positions for all unique links. key_vectors points always
        # carry a zero offset (classic VectorOptimizer behavior); only
        # optional contact points may have a non-zero tip_offset.
        positions = self.robot.compute_points_batch(
            qpos,
            self._kv_computed_link_indices,
            self._kv_computed_link_offsets,
        ) * M_TO_CM  # (num_unique_links, 3)

        # Jacobians: (num_unique_links, 3, nq)
        Js = self.robot.compute_all_jacobians_batch_with_offsets(
            qpos,
            self._kv_computed_link_indices,
            self._kv_computed_link_offsets,
        ) * M_TO_CM

        # Per-vector positions and Jacobians
        origin_pos = positions[self._kv_origin_indices]  # (N, 3)
        task_pos   = positions[self._kv_task_indices]    # (N, 3)
        J_origin   = Js[self._kv_origin_indices]         # (N, 3, nq)
        J_task     = Js[self._kv_task_indices]           # (N, 3, nq)

        # Residuals
        robot_vec = task_pos - origin_pos                # (N, 3)
        diff      = robot_vec - target_vectors           # (N, 3)
        dist      = np.linalg.norm(diff, axis=1)         # (N,)

        # Mean Huber loss
        total_loss = float(np.mean(huber_loss_np(dist, self.huber_delta)))

        # Analytical gradient via chain rule
        huber_grad  = huber_loss_grad_np(dist, self.huber_delta)  # (N,)
        diff_normed = diff / (dist[:, None] + 1e-8)               # (N, 3)

        total_grad = np.zeros(self.num_joints, dtype=np.float64)
        N = self.num_vectors
        for i in range(N):
            J_diff = J_task[i] - J_origin[i]                      # (3, nq)
            total_grad += (huber_grad[i] / N) * (diff_normed[i] @ J_diff)

        # Pinch contact: pull the thumb tip and the closest finger tip
        # together once they are within d2 of each other (alpha > 0).
        if contact is not None and self._has_contact:
            partner, alpha = contact
            if alpha > 0.0:
                thumb_pos = positions[self._contact_thumb_link_idx]
                finger_pos = positions[self._contact_finger_link_indices[partner]]
                J_thumb = Js[self._contact_thumb_link_idx]
                J_finger = Js[self._contact_finger_link_indices[partner]]

                contact_diff = thumb_pos - finger_pos
                contact_weight = self.w_contact * alpha
                total_loss += contact_weight * float(np.dot(contact_diff, contact_diff))
                total_grad += 2.0 * contact_weight * (contact_diff @ (J_thumb - J_finger))

        # Capsule self-collision between fingers (optional).
        if self._sc_enabled and self._sc_weight > 0.0 and self._sc_pair_a.size:
            sc_loss, sc_grad = self._self_collision_term(positions, Js)
            total_loss += sc_loss
            total_grad += sc_grad

        if self._flex_joints.size:
            angles = qpos[self._flex_joints]
            total_flex = angles.sum(axis=1)
            deficit = np.maximum(total_flex[:, None] * self._flex_shares - angles[:, 1:], 0.0)
            total_loss += self._flex_weight * float(np.sum(deficit ** 2))
            slope = 2.0 * self._flex_weight * deficit
            flex_grad = np.repeat((slope @ self._flex_shares)[:, None], 3, axis=1)
            flex_grad[:, 1:] -= slope
            np.add.at(total_grad, self._flex_joints, flex_grad)

        if self._thumb_lateral_preference and self._thumb_lateral_preference['enabled'] \
                and self._thumb_lateral_preference['weight'] > 0.0 and self._thumb_lateral_gate > 0.0:
            root, other = self._thumb_lateral_indices
            share = self._thumb_lateral_preference['root_share']
            other_sign = self._thumb_lateral_preference['other_sign']
            weight = self._thumb_lateral_preference['weight'] * self._thumb_lateral_gate
            root_min = self._thumb_lateral_preference.get('root_min_rad')
            if root_min is not None:
                # Hinge: keep the root joint at or above root_min while the
                # gate is open; the other joint is left free for opposition.
                deficit = root_min - qpos[root]
                if deficit > 0.0:
                    total_loss += weight * deficit ** 2
                    total_grad[root] -= 2.0 * weight * deficit
            else:
                # residual = 0 means the root carries ``share`` of the lateral
                # motion; other_sign flips the other joint when both contribute
                # in the same lateral direction.
                residual = share * other_sign * qpos[other] + (1.0 - share) * qpos[root]
                total_loss += weight * residual ** 2
                total_grad[other] += 2.0 * weight * residual * share * other_sign
                total_grad[root] += 2.0 * weight * residual * (1.0 - share)

        if self._thumb_ip_cap is not None and self._thumb_ip_cap['max_rad'] is not None \
                and self._thumb_ip_cap['weight'] > 0.0:
            ip = self._thumb_ip_cap_index
            excess = qpos[ip] - self._thumb_ip_cap['max_rad']
            if excess > 0.0:
                weight = self._thumb_ip_cap['weight']
                total_loss += weight * excess ** 2
                total_grad[ip] += 2.0 * weight * excess

        for weight, target, joints in self._prior_groups:
            delta = qpos[joints] - target
            total_loss += weight * float(np.sum(delta ** 2))
            np.add.at(total_grad, joints, 2.0 * weight * delta)

        # Regularization: penalize large joint velocity
        if last_qpos is not None:
            delta = qpos - last_qpos
            total_loss += self.norm_delta * float(np.sum(delta ** 2))
            total_grad += 2.0 * self.norm_delta * delta

        return total_loss, total_grad

    # ------------------------------------------------------------------
    # NLopt objective factory
    # ------------------------------------------------------------------

    def _get_objective(
        self,
        target_vectors: np.ndarray,
        last_qpos: Optional[np.ndarray],
        contact: Optional[tuple[int, float]] = None,
    ):
        """Create NLopt objective function with analytical gradient.

        The objective operates on independent joints only (num_opt_vars).
        Mimic joints are expanded internally before FK, and the gradient is
        mapped back via chain rule.
        """
        target_vectors = np.asarray(target_vectors, dtype=np.float64)
        if last_qpos is not None:
            last_qpos = np.asarray(last_qpos, dtype=np.float64)

        def objective(x: np.ndarray, grad_out: np.ndarray) -> float:
            opt_vars  = np.asarray(x, dtype=np.float64)
            full_qpos = self.expand_to_full_qpos(opt_vars)

            loss, full_grad = self._loss_and_grad(full_qpos, target_vectors, last_qpos, contact)

            if grad_out.size > 0:
                grad_out[:] = self.map_gradient_to_independent(full_grad)

            if self._enable_timing:
                self._timing.record_iter_loss(float(loss))

            return float(loss)

        return objective

    # ------------------------------------------------------------------
    # BaseOptimizer interface
    # ------------------------------------------------------------------

    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles given MediaPipe keypoints."""
        if self._enable_timing:
            self._timing.start_frame()

        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        if mediapipe_keypoints.shape != (21, 3):
            raise ValueError(f"Expected shape (21, 3), got {mediapipe_keypoints.shape}")

        target_vectors = self._compute_target_vectors(mediapipe_keypoints)
        self._set_thumb_lateral_gate(mediapipe_keypoints)
        contact = self._compute_contact_alpha(mediapipe_keypoints) if self._has_contact else None
        reg_qpos  = self._get_reg_qpos(last_qpos)
        init_qpos = self._get_init_qpos(last_qpos)

        objective_fn = self._get_objective(target_vectors, reg_qpos, contact)
        result = self._run_optimization(objective_fn, init_qpos)

        if self._enable_timing:
            self._timing.end_frame(self.opt.get_numevals())

        return result

    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute loss for given joint angles."""
        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        target_vectors = self._compute_target_vectors(mediapipe_keypoints)
        self._set_thumb_lateral_gate(mediapipe_keypoints)
        contact = self._compute_contact_alpha(mediapipe_keypoints) if self._has_contact else None
        loss, _ = self._loss_and_grad(
            np.asarray(qpos, dtype=np.float64), target_vectors, None, contact
        )
        return float(loss)

    # ------------------------------------------------------------------
    # Timing (required by benchmark_frames.py)
    # ------------------------------------------------------------------

    def get_timing_stats(self) -> TimingStats:
        """Get timing statistics."""
        return self._timing

    def reset_timing_stats(self):
        """Reset timing statistics."""
        self._timing.reset()

    def set_timing_enabled(self, enabled: bool):
        """Enable or disable timing instrumentation."""
        self._enable_timing = enabled
