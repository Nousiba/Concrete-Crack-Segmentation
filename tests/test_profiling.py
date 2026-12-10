"""Tests for stage-level pipeline profiling."""
import unittest

import numpy as np

from src.pipeline import run_pipeline
from src.profiling import profile_pipeline


class ProfilingTests(unittest.TestCase):
    def test_profiled_predictions_match_regular_pipeline(self):
        rng = np.random.default_rng(31)
        image = rng.integers(0, 256, (48, 53), dtype=np.uint8)
        for name in ("A", "B", "C"):
            config = {"smoothing_kernel": 3, "frequency_cutoff": 20}
            expected, _, _ = run_pipeline(image, name, config)
            actual, stages, measurement, timings = profile_pipeline(
                image, name, config
            )
            np.testing.assert_array_equal(actual, expected)
            self.assertIn("prediction", stages)
            self.assertEqual(measurement["crack_pixels"], int(actual.sum()))
            self.assertIn("total_stages", timings)
            self.assertTrue(all(value >= 0 for value in timings.values()))


if __name__ == "__main__":
    unittest.main()
