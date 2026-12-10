"""Verification tests for the team's NumPy reference implementations."""
import unittest

import cv2
import numpy as np

from src.numpy_ops import (
    numpy_contrast_stretch,
    numpy_dilate,
    numpy_erode,
    numpy_gaussian_filter_reflect,
    numpy_global_threshold,
    numpy_iou_score,
    numpy_mean_filter_reflect,
    numpy_median_filter_reflect,
    numpy_negative,
    numpy_sobel_magnitude,
)


class NumpyOperationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.array(
            [[10, 20, 30, 40, 50],
             [60, 70, 80, 90, 100],
             [110, 120, 130, 140, 150],
             [160, 170, 180, 190, 200],
             [210, 220, 230, 240, 250]], dtype=np.uint8
        )
        self.mask = np.array(
            [[0, 0, 0, 0, 0],
             [0, 1, 1, 0, 0],
             [0, 1, 1, 0, 0],
             [0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0]], dtype=np.uint8
        )

    def test_global_threshold_matches_numpy_definition(self):
        expected = (self.image < 100).astype(np.uint8)
        np.testing.assert_array_equal(numpy_global_threshold(self.image, 100), expected)

    def test_iou_known_and_empty_cases(self):
        truth = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])
        self.assertAlmostEqual(numpy_iou_score(truth, prediction), 1 / 3)
        self.assertEqual(numpy_iou_score(np.zeros((2, 2)), np.zeros((2, 2))), 1.0)

    def test_negative_matches_opencv(self):
        np.testing.assert_array_equal(numpy_negative(self.image), cv2.bitwise_not(self.image))

    def test_contrast_stretch_endpoints(self):
        result = numpy_contrast_stretch(self.image)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)

    def test_mean_filter_matches_opencv(self):
        expected = cv2.blur(self.image, (3, 3), borderType=cv2.BORDER_REFLECT)
        np.testing.assert_array_equal(numpy_mean_filter_reflect(self.image), expected)

    def test_median_filter_matches_opencv(self):
        expected = cv2.medianBlur(self.image, 3)
        np.testing.assert_array_equal(numpy_median_filter_reflect(self.image), expected)

    def test_gaussian_filter_close_to_opencv(self):
        expected = cv2.GaussianBlur(
            self.image, (3, 3), sigmaX=1.0, borderType=cv2.BORDER_REFLECT
        )
        actual = numpy_gaussian_filter_reflect(self.image, 3, 1.0)
        self.assertLessEqual(int(np.max(np.abs(actual.astype(int) - expected.astype(int)))), 1)

    def test_sobel_magnitude_matches_opencv(self):
        gx = cv2.Sobel(self.image, cv2.CV_64F, 1, 0, ksize=3,
                       borderType=cv2.BORDER_REFLECT)
        gy = cv2.Sobel(self.image, cv2.CV_64F, 0, 1, ksize=3,
                       borderType=cv2.BORDER_REFLECT)
        expected = cv2.magnitude(gx, gy)
        np.testing.assert_allclose(numpy_sobel_magnitude(self.image), expected)

    def test_dilation_matches_opencv(self):
        kernel = np.ones((3, 3), dtype=np.uint8)
        expected = cv2.dilate(self.mask, kernel)
        np.testing.assert_array_equal(numpy_dilate(self.mask, kernel), expected)

    def test_erosion_matches_opencv(self):
        kernel = np.ones((3, 3), dtype=np.uint8)
        expected = cv2.erode(self.mask, kernel)
        np.testing.assert_array_equal(numpy_erode(self.mask, kernel), expected)


if __name__ == "__main__":
    unittest.main()
