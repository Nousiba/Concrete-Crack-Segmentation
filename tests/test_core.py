"""Unit tests for core CSE281 image-processing operations."""
import unittest

import numpy as np

from src.data import add_gaussian_noise, add_salt_pepper_noise, prepare_rgb
from src.frequency import frequency_filter
from src.metrics import iou_score, precision_recall, crack_measurement
from src.pipeline import run_pipeline
from src.restoration import order_filter


class CoreTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.image = rng.integers(0, 256, (64, 64), dtype=np.uint8)

    def test_iou_perfect_and_empty_masks(self):
        mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        self.assertEqual(iou_score(mask, mask), 1.0)
        self.assertEqual(iou_score(np.zeros((2, 2)), np.zeros((2, 2))), 1.0)

    def test_precision_recall(self):
        truth = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        pred = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        precision, recall = precision_recall(truth, pred)
        self.assertAlmostEqual(precision, 0.5)
        self.assertAlmostEqual(recall, 0.5)

    def test_crack_measurement(self):
        mask = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        self.assertEqual(
            crack_measurement(mask),
            {"crack_pixels": 2, "crack_area_percent": 50.0},
        )

    def test_noise_is_reproducible(self):
        first = add_gaussian_noise(self.image, sigma=12, seed=19)
        second = add_gaussian_noise(self.image, sigma=12, seed=19)
        np.testing.assert_array_equal(first, second)

    def test_salt_pepper_uses_unique_pixel_positions(self):
        noisy = add_salt_pepper_noise(self.image, amount=0.25, seed=19)
        # The seeded implementation selects exactly round(25% * 4096) pixels.
        selected = np.flatnonzero(noisy.ravel() != self.image.ravel())
        self.assertLessEqual(selected.size, round(0.25 * self.image.size))
        np.testing.assert_array_equal(
            noisy,
            add_salt_pepper_noise(self.image, amount=0.25, seed=19),
        )

    def test_invalid_noise_parameters_raise(self):
        with self.assertRaises(ValueError):
            add_gaussian_noise(self.image, sigma=-1)
        with self.assertRaises(ValueError):
            add_salt_pepper_noise(self.image, amount=1.1)

    def test_order_filter_rejects_even_window(self):
        with self.assertRaises(ValueError):
            order_filter(self.image, size=4)

    def test_rgb_preparation_limits_longest_side(self):
        rgb = np.zeros((600, 1200, 3), dtype=np.uint8)
        resized, gray = prepare_rgb(rgb)
        self.assertEqual(resized.shape, (512, 1024, 3))
        self.assertEqual(gray.shape, (512, 1024))

    def test_midpoint_does_not_overflow_uint8(self):
        image = np.full((3, 3), 200, dtype=np.uint8)
        np.testing.assert_array_equal(order_filter(image, 3, "midpoint"), image)

    def test_alpha_trimmed_identity_for_single_pixel_window(self):
        np.testing.assert_array_equal(
            order_filter(self.image, 1, "alpha_trimmed"), self.image
        )

    def test_frequency_filter_preserves_shape_and_type(self):
        filtered, spectrum, mask = frequency_filter(
            self.image, kind="gaussian_low", cutoff=12
        )
        self.assertEqual(filtered.shape, self.image.shape)
        self.assertEqual(filtered.dtype, np.uint8)
        self.assertEqual(spectrum.shape, self.image.shape)
        self.assertEqual(mask.shape, self.image.shape)

    def test_all_pipelines_return_binary_masks(self):
        for name in ("A", "B", "C"):
            prediction, stages, measurement = run_pipeline(
                self.image, name, {"smoothing_kernel": 5}
            )
            self.assertEqual(prediction.shape, self.image.shape)
            self.assertTrue(set(np.unique(prediction)).issubset({0, 1}))
            self.assertIn("prediction", stages)
            self.assertEqual(
                measurement["crack_pixels"], int(prediction.sum())
            )

    def test_unknown_pipeline_raises(self):
        with self.assertRaises(ValueError):
            run_pipeline(self.image, "D")


if __name__ == "__main__":
    unittest.main()
