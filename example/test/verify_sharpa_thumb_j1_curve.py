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

    def test_left_and_mediapipe_are_unchanged(self):
        mediapipe = CONFIG.parents[1] / 'mediapipe/mediapipe_sharpa_hand.yaml'
        for config, side in ((CONFIG, 'left'), (mediapipe, 'right')):
            retargeter = Retargeter.from_yaml(config, side)
            qpos = np.full(retargeter.num_joints, 0.10)
            np.testing.assert_array_equal(retargeter._joint_command(qpos, True), qpos)


if __name__ == '__main__':
    unittest.main()
