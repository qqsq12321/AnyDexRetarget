"""Regression checks for Sharpa thumb configurations (no hardware)."""
from copy import deepcopy
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from anydexretarget import Retargeter

CONFIG = ROOT / 'example/config/adaptive/pico4/pico4_sharpa_hand_thumb_tracking.yaml'


class _ThumbTestBase:
    @classmethod
    def setUpClass(cls):
        with (ROOT / 'example/data/avp1.pkl').open('rb') as stream:
            cls.frames = pickle.load(stream)

    config_path = CONFIG

    def setUp(self):
        self.r = Retargeter.from_yaml(self.config_path, 'right')
        self.opt = self.r.optimizer
        self.opt.set_timing_enabled(False)
        self.raw = self.frames[376]['right_fingers']
        _, info = self.r.retarget_verbose(self.raw)
        self.source = info['mediapipe_kp']
        self.r.reset()

    def test_analytic_gradient_with_finite_differences(self):
        opt = self.opt
        alphas = opt._compute_pinch_alpha(self.source)
        tips, dirs, full = opt._compute_adaptive_targets(self.source, alphas)
        thumb = opt._compute_thumb_tip_target(self.source)
        x = opt._get_init_qpos(None).astype(float) + 0.025
        objective = opt._get_objective_analytical(tips, dirs, full, alphas, None, thumb)
        analytic = np.empty_like(x)
        objective(x, analytic)
        h = 1e-6
        numeric = np.array([(objective(x + d, np.empty(0)) - objective(x - d, np.empty(0))) / (2*h)
                            for d in np.eye(len(x)) * h])
        np.testing.assert_allclose(analytic, numeric, atol=2e-6, rtol=1e-6)

    def test_positive_j1_amplification_is_120_percent_of_previous_gain(self):
        previous_cfg = deepcopy(self.r.config)
        previous_cfg['retarget']['thumb_positive_curve']['right']['boost'] = 0.18
        previous = Retargeter.from_config(previous_cfg, 'right')
        idx = self.opt.robot.dof_joint_names.index('right_thumb_CMC_FE')
        upper = self.opt.opt_upper_bounds[idx]
        for angle in np.linspace(self.opt.opt_lower_bounds[idx], upper, 101):
            q = np.zeros(self.r.num_joints)
            q[idx] = angle
            boosted = self.r._joint_command(q, apply_filter=False)[idx]
            original = previous._joint_command(q, apply_filter=False)[idx]
            self.assertAlmostEqual(boosted - angle, 1.2 * (original - angle))
            self.assertLessEqual(boosted, upper)

    def test_curve_changes_only_j1_after_filtering(self):
        no_boost_cfg = deepcopy(self.r.config)
        no_boost_cfg['retarget']['thumb_positive_curve']['right']['enabled'] = False
        reference = Retargeter.from_config(no_boost_cfg, 'right')
        idx = self.opt.robot.dof_joint_names.index('right_thumb_CMC_FE')
        gains = []
        for entry in self.frames[360:375]:
            raw = entry['right_fingers']
            base = reference.retarget(raw)
            boosted = self.r.retarget(raw)
            np.testing.assert_array_equal(np.delete(boosted, idx), np.delete(base, idx))
            gains.append(boosted[idx] - base[idx])
        self.assertGreater(max(gains), 0.01)


class ThumbTrackingTests(_ThumbTestBase, unittest.TestCase):
    def test_selected_config(self):
        opt = self.opt
        self.assertFalse(opt.enable_pinch_optimization)
        self.assertEqual(opt.w_contact, 0.0)
        self.assertEqual(opt.w_full_hand, 1.0)
        self.assertEqual(opt.w_thumb_full_hand, 0.0)
        self.assertGreater(opt.w_thumb_tip, 0.0)
        signs = {opt.robot.dof_joint_names[i]: sign for i, sign in zip(opt.thumb_sign_indices, opt.thumb_sign_values)}
        self.assertEqual(signs, {'right_thumb_CMC_AA': -1., 'right_thumb_MCP_FE': 1.})

    def test_tracks_tip_but_ignores_intermediate_thumb_points(self):
        original = self.r.retarget(self.raw, apply_filter=False)
        self.r.reset()
        missing_ip = self.raw.copy()
        missing_ip[1:4] = np.nan
        changed = self.r.retarget(missing_ip, apply_filter=False)
        np.testing.assert_array_equal(changed, original)

        self.r.reset()
        shifted_tip = self.raw.copy()
        shifted_tip[4] += [0.012, -0.008, 0.004]
        changed = self.r.retarget(shifted_tip, apply_filter=False)
        thumb = [i for i, name in enumerate(self.opt.robot.dof_joint_names) if '_thumb_' in name]
        self.assertGreater(np.linalg.norm((changed - original)[thumb]), 0.015)
        np.testing.assert_array_equal(self.opt._compute_pinch_alpha(self.source), 0.)



class AdaptiveThumbTests(_ThumbTestBase, unittest.TestCase):
    config_path = CONFIG.with_name('pico4_sharpa_hand_adaptive_thumb.yaml')

    def test_selected_config(self):
        opt = self.opt
        self.assertTrue(opt.enable_pinch_optimization)
        self.assertEqual(opt.w_contact, 6.0)
        self.assertEqual(opt.w_full_hand, 1.0)
        self.assertEqual(opt.w_thumb_full_hand, opt.w_full_hand)
        self.assertEqual(opt.w_thumb_tip, 0.0)
        signs = {opt.robot.dof_joint_names[i]: sign for i, sign in zip(opt.thumb_sign_indices, opt.thumb_sign_values)}
        self.assertEqual(signs, {'right_thumb_CMC_AA': -1., 'right_thumb_MCP_FE': 1.})

    def test_far_thumb_uses_intermediate_landmarks_and_near_thumb_restores_pinch(self):
        opt = self.opt
        far = self.source.copy()
        tips = [8, 12, 16, 20]
        far[tips] = far[4] + [0.06, 0., 0.]
        np.testing.assert_array_equal(opt._compute_pinch_alpha(far), np.zeros(5))
        q = opt.neutral_qpos.copy()
        shifted = far.copy()
        shifted[3] += [0.02, -0.012, 0.008]  # Move IP, keeping the thumb tip fixed.
        self.assertGreater(abs(opt.compute_cost(q, far) - opt.compute_cost(q, shifted)), 1e-4)
        near = far.copy()
        near[8] = near[4] + [0.03, 0., 0.]
        np.testing.assert_allclose(opt._compute_pinch_alpha(near), [0.5, 0.5, 0., 0., 0.], atol=1e-7)


class AvpAdaptiveThumbTests(AdaptiveThumbTests):
    config_path = CONFIG.parents[1] / 'avp/avp_sharpa_hand_adaptive_thumb.yaml'

    def test_keeps_stock_avp_config(self):
        tuned = deepcopy(self.r.config)
        tuned['retarget'].pop('thumb_positive_curve')
        tuned['retarget'].pop('thumb_joint_signs')
        stock_path = self.config_path.with_name('avp_sharpa_hand.yaml')
        stock = Retargeter.from_yaml(stock_path, 'right')
        self.assertEqual(tuned, stock.config)


class FullHandVecTests(_ThumbTestBase, unittest.TestCase):
    config_path = CONFIG.parents[1] / 'avp/fullhandvec.yaml'

    def test_five_fingers_keep_fullhandvec_at_contact(self):
        opt = self.opt
        self.assertFalse(opt.enable_pinch_optimization)
        self.assertEqual(opt.w_contact, 0.0)
        self.assertEqual(opt.w_thumb_tip, 0.0)
        self.assertEqual(opt.w_thumb_full_hand, opt.w_full_hand)
        self.assertGreater(opt.w_full_hand, 0.0)
        source = self.source.copy()
        source[[8, 12, 16, 20]] = source[4]
        np.testing.assert_array_equal(opt._compute_pinch_alpha(source), np.zeros(5))
        tips, dirs, full = opt._compute_adaptive_targets(source)
        q = opt.neutral_qpos.copy()
        alpha = opt._compute_pinch_alpha(source)
        loss, grad = opt._loss_and_grad_analytical(q, tips, dirs, full, alpha, None)
        # TipDirVec targets are ignored even when the recorded tips touch.
        changed_loss, changed_grad = opt._loss_and_grad_analytical(
            q, tips + 10.0, -dirs, full, alpha, None,
        )
        self.assertEqual(loss, changed_loss)
        np.testing.assert_array_equal(grad, changed_grad)
        # Each digit's intermediate landmark still has a nonzero effect.
        nf = opt.num_fingers
        for digit in range(nf):
            changed_full = full.copy()
            changed_full[digit] += [30.0, -25.0, 10.0]
            changed_loss, _ = opt._loss_and_grad_analytical(q, tips, dirs, changed_full, alpha, None)
            self.assertNotAlmostEqual(loss, changed_loss)

    def test_matches_adaptive_calibration_and_thumb_preferences(self):
        ref = Retargeter.from_yaml(AvpAdaptiveThumbTests.config_path, 'right')
        actual = self.r.config['retarget']
        for key in ('segment_scaling', 'mediapipe_rotation', 'norm_delta', 'huber_delta',
                    'thumb_joint_signs', 'thumb_positive_curve'):
            self.assertEqual(actual[key], ref.config['retarget'][key])
        self.assertEqual(self.r.lp_filter.alpha, ref.lp_filter.alpha)


if __name__ == '__main__':
    unittest.main()
