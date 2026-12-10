"""Tests that the fast Pipeline B path matches the reference pipeline."""
import unittest

import numpy as np

from src.pipeline import run_pipeline
from src.pipeline_fast import run_pipeline_fast, sobel_mask
from src.segmentation import gradient_masks


class PipelineFastTests(unittest.TestCase):
    def test_sobel_mask_matches_gradient_masks(self):
        rng = np.random.default_rng(23)
        image = rng.integers(0, 256, (41, 57), dtype=np.uint8)
        np.testing.assert_array_equal(
            sobel_mask(image), gradient_masks(image)["sobel"]
        )

    def test_fast_predictions_match_reference(self):
        rng = np.random.default_rng(29)
        configs = [
            {},
            {"smoothing_kernel": 3},
            {"smoothing_kernel": 7, "adaptive_block_size": 31,
             "adaptive_C": 5},
        ]
        for shape in ((32, 32), (61, 47), (120, 90)):
            image = rng.integers(0, 256, shape, dtype=np.uint8)
            for config in configs:
                with self.subTest(shape=shape, config=config):
                    expected, _, expected_measurement = run_pipeline(
                        image, "B", config
                    )
                    actual, stages, measurement = run_pipeline_fast(
                        image, config
                    )
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(measurement, expected_measurement)
                    self.assertIn("prediction", stages)


if __name__ == "__main__":
    unittest.main()
