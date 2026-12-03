import unittest

import numpy as np

from tracegan_pytorch.cycles import MARGINS, apply_dryer_profile, dryer_profile_targets


class DryerProfileTests(unittest.TestCase):
    def test_training_donors_require_both_quartiles_and_dryer_label(self):
        durations = np.array([8, 16, 24, 32, 8])
        labels = np.array([1, 1, 1, 1, 0])
        watts = np.zeros((5, 1, 700))
        for i, power in enumerate([100, 80, 50, 20, 200]):
            watts[i, 0, 304:304+durations[i]] = power
        self.assertEqual(dryer_profile_targets(watts, labels, durations), [(8, 100.)])
        watts[0] = 0
        with self.assertRaisesRegex(ValueError, "no short"):
            dryer_profile_targets(watts, labels, durations)

    def test_time_compression_keeps_skipped_peak_and_margins(self):
        interior = np.repeat([3., 40., 5., 12.], 8).astype(np.float32)
        wave = np.pad(interior, MARGINS[1], constant_values=(1, 2))
        result, = apply_dryer_profile([wave], [(8, 40.)])
        np.testing.assert_array_equal(result, np.pad(np.full(8, 40.), 304, constant_values=(1, 2)))
        np.testing.assert_array_equal(wave[304:-304], interior)

    def test_target_mean_with_zeros_and_unreachable_power(self):
        wave = np.pad(np.array([0, 2, 4, 10], dtype=np.float32), 304)
        result, = apply_dryer_profile([wave], [(4, 5.)])
        self.assertAlmostEqual(result[304:-304].mean(), 5., places=5)
        self.assertEqual(result[304], 0.)
        self.assertEqual(result.max(), 10.)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            apply_dryer_profile([wave], [(4, 12.)])
