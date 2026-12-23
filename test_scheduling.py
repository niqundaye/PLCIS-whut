"""Unit checks for profiles, admission and task accounting."""

import unittest

import numpy as np

from environment import VEC, demo, validate_profiles


class AdmissionTests(unittest.TestCase):
    def test_out_of_range(self):
        for eds in (10, 20, 30):
            trace = np.zeros((4, eds, 2))
            env = VEC(demo(), eds, 5, trace=trace, require_coverage=True)
            for _ in range(eds):
                self.assertFalse(env.mask.any())
                _, _, info = env.step(None)
                self.assertEqual(info["completed"], 0)
            standalone = VEC(demo(), eds, 5, trace=trace, require_coverage=False)
            self.assertEqual(np.flatnonzero(standalone.mask).tolist(), [0])

    def test_local_limits(self):
        for settings in ({"deadline_s": 0.1}, {"energy_j": 0.1}):
            env = VEC(demo(), **settings)
            self.assertFalse(env.mask[0])
            with self.assertRaises(ValueError):
                env.step(0)

    def test_noise_lookup(self):
        rows = demo()
        with self.assertRaises(ValueError):
            validate_profiles(rows, require_noise=True)
        for b, row in enumerate(rows[:-1]):
            row["noise_levels"] = [0.01 * (b + z + 1) for z in range(5)]
        validate_profiles(rows, require_noise=True)
        env = VEC(rows)
        a = int(np.flatnonzero(env.mask & (env.z == 3))[0])
        _, _, info = env.step(a)
        self.assertEqual(info["sigma"], rows[env.b[a]]["noise_levels"][3])
        self.assertIsNone(env.step(0)[2]["sigma"])

    def test_bad_inputs(self):
        for key, value in (("pld", [1.2] * 5), ("mbit", -1), ("generator_s", np.nan)):
            rows = demo()
            rows[1][key] = value
            with self.assertRaises(ValueError):
                VEC(rows)
