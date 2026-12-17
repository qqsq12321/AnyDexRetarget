"""Verify the Pico 4 → Sharpa J1 command curve without connecting hardware."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from anydexretarget import Retargeter

CONFIG = PROJECT_ROOT / 'example/config/adaptive/pico4/pico4_sharpa_hand.yaml'


def j1_index(retargeter):
    return retargeter.optimizer.robot.dof_joint_names.index(
        f'{retargeter.hand_side}_thumb_CMC_FE'
    )


class ThumbJ1CurveTest(unittest.TestCase):
    def test_positive_gain_and_joint_limit(self):
        retargeter = Retargeter.from_yaml(CONFIG)
        idx = j1_index(retargeter)
        upper = retargeter.optimizer.opt_upper_bounds[idx]
        angles = np.linspace(-0.1, upper, 1001)
        qpos = np.full(retargeter.num_joints, 0.07)
        outputs = []
        for angle in angles:
            qpos[idx] = angle
            output = retargeter._joint_command(qpos, apply_filter=False)
            outputs.append(output[idx])
            self.assertEqual(qpos[idx], angle)
            np.testing.assert_array_equal(np.delete(output, idx), np.delete(qpos, idx))
        outputs = np.asarray(outputs)
        interior = (angles > 0) & (angles < upper)
        np.testing.assert_array_equal(outputs[~interior], angles[~interior])
        self.assertTrue((np.diff(outputs) > 0).all())
        self.assertTrue((outputs[interior] > angles[interior]).all())
        self.assertTrue((outputs[interior] < upper).all())
        self.assertTrue((np.diff(outputs[interior] / angles[interior]) < 0).all())
        qpos[idx] = 0.0
        self.assertEqual(retargeter._joint_command(qpos, apply_filter=False)[idx], 0.0)

    def test_apis_and_filter_match_unmodified_pipeline_except_positive_j1(self):
        enabled = Retargeter.from_yaml(CONFIG)
        disabled = Retargeter.from_yaml(CONFIG)
        disabled.config['retarget']['thumb_positive_curve']['right']['enabled'] = False
        disabled = Retargeter.from_config(disabled.config)
        idx = j1_index(enabled)
        # Start positive and cross zero so the test catches boost fed into filter history.
        raw = []
        for angle in (0.10, 0.13, -0.16, -0.10, 0.90, 1.40):
            qpos = np.zeros(enabled.num_joints)
            qpos[idx] = angle
            raw.append(qpos)
        for retargeter in (enabled, disabled):
            retargeter.optimizer.solve = Mock(side_effect=iter(raw))
        landmarks = np.zeros((21, 3))
        landmarks[[0, 5, 9], :2] = [[0, 0], [1, 2], [0, 2]]
        with np.errstate(invalid='raise', divide='raise'):
            for i, qpos in enumerate(raw):
                if i % 2:
                    output, info = enabled.retarget_verbose(landmarks)
                    np.testing.assert_array_equal(info['qpos_unfiltered'], qpos)
                    np.testing.assert_array_equal(info['qpos'], output)
                else:
                    output = enabled.retarget(landmarks)
                reference = disabled.retarget(landmarks)
                np.testing.assert_array_equal(np.delete(output, idx), np.delete(reference, idx))
                np.testing.assert_array_equal(enabled.lp_filter.y, disabled.lp_filter.y)
                if reference[idx] > 0:
                    self.assertGreater(output[idx], reference[idx])
                else:
                    self.assertEqual(output[idx], reference[idx])

    def test_pico_config_disables_pinch_and_thumb_vector_loss_only(self):
        retargeter = Retargeter.from_yaml(CONFIG)
        optimizer = retargeter.optimizer
        self.assertFalse(optimizer.enable_pinch_optimization)
        self.assertEqual(optimizer.w_contact, 0.0)
        self.assertEqual(optimizer.w_thumb_full_hand, 0.0)
        self.assertEqual(optimizer.w_full_hand, 1.0)

        # Pinched source landmarks must not trigger alpha/contact optimization.
        keypoints = np.zeros((21, 3), dtype=np.float64)
        keypoints[0] = [0.0, 0.0, 0.0]
        for finger, base in enumerate(([0.01, 0.0, 0.0], [0.0, 0.02, 0.0],
                                       [-0.01, 0.02, 0.0], [-0.02, 0.01, 0.0],
                                       [-0.03, 0.0, 0.0])):
            for joint in range(4):
                keypoints[1 + finger * 4 + joint] = np.asarray(base) + [0, joint * 0.01, 0]
        keypoints[4] = keypoints[8]  # thumb and index tips coincide
        alphas = optimizer._compute_pinch_alpha(keypoints)
        np.testing.assert_array_equal(alphas, np.zeros(optimizer.num_fingers))
        tip, dirs, full = optimizer._compute_adaptive_targets(keypoints, alphas)

        def evaluate(target_full):
            objective = optimizer._get_objective_analytical(
                tip, dirs, target_full, alphas, None
            )
            x = optimizer._get_init_qpos(None)
            grad = np.empty_like(x)
            value = objective(x, grad)
            return value, grad

        baseline_value, baseline_grad = evaluate(full)
        thumb_only_changed = full.copy()
        nf = optimizer.num_fingers
        thumb_only_changed[[0, nf, 2 * nf]] += np.array([[0.03, -0.02, 0.01]])
        thumb_value, thumb_grad = evaluate(thumb_only_changed)
        self.assertAlmostEqual(thumb_value, baseline_value, places=10)
        np.testing.assert_allclose(thumb_grad, baseline_grad, atol=1e-10, rtol=1e-10)

        index_changed = full.copy()
        index_changed[[1, nf + 1, 2 * nf + 1]] += np.array([[0.03, -0.02, 0.01]])
        index_value, index_grad = evaluate(index_changed)
        self.assertNotAlmostEqual(index_value, baseline_value, places=6)
        self.assertGreater(np.linalg.norm(index_grad - baseline_grad), 1e-6)

    def test_left_and_mediapipe_are_unchanged(self):
        mediapipe = CONFIG.parents[1] / 'mediapipe/mediapipe_sharpa_hand.yaml'
        for config, side in ((CONFIG, 'left'), (mediapipe, 'right')):
            retargeter = Retargeter.from_yaml(config, side)
            qpos = np.full(retargeter.num_joints, 0.10)
            np.testing.assert_array_equal(retargeter._joint_command(qpos, True), qpos)


if __name__ == '__main__':
    unittest.main()
