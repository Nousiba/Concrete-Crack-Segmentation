"""Tests for the lossless mask codecs in src/compression.py."""
import unittest

import numpy as np

from src.compression import (
    huffman_decode, huffman_encode, measure, rle_decode, rle_encode
)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.random_mask = (rng.random((37, 53)) < 0.2).astype(np.uint8)

    def test_rle_round_trip(self):
        for mask in (
            self.random_mask,
            np.zeros((9, 11), np.uint8),
            np.ones((9, 11), np.uint8),
            np.array([[1, 0, 1, 0, 1]], np.uint8),
        ):
            with self.subTest(shape=mask.shape):
                np.testing.assert_array_equal(
                    rle_decode(rle_encode(mask)), mask
                )

    def test_huffman_round_trip(self):
        for mask in (
            self.random_mask,
            np.zeros((9, 11), np.uint8),
            np.ones((9, 11), np.uint8),
            np.array([[1, 0, 1, 0, 1]], np.uint8),
        ):
            with self.subTest(shape=mask.shape):
                np.testing.assert_array_equal(
                    huffman_decode(huffman_encode(mask)), mask
                )

    def test_both_codecs_beat_one_bit_per_pixel(self):
        mask = np.zeros((200, 200), np.uint8)
        mask[40:44, 10:190] = 1
        sizes = measure(mask)
        self.assertLess(sizes["rle_bits_per_pixel"], 1.0)
        self.assertLess(sizes["huffman_bits_per_pixel"], 1.0)
        self.assertGreater(sizes["rle_ratio_vs_packed"], 2.0)
        self.assertGreater(sizes["huffman_ratio_vs_packed"], 2.0)
        self.assertGreater(sizes["rle_ratio_vs_uint8"], 8.0)

    def test_measure_counts_pixels(self):
        sizes = measure(self.random_mask)
        self.assertEqual(sizes["pixels"], 37 * 53)
        self.assertEqual(sizes["crack_pixels"], int(self.random_mask.sum()))
        self.assertEqual(sizes["packed_bytes"], int(np.ceil(37 * 53 / 8)))

    def test_empty_and_three_dimensional_masks_are_rejected(self):
        with self.assertRaises(ValueError):
            rle_encode(np.zeros((0, 5), np.uint8))
        with self.assertRaises(ValueError):
            huffman_encode(np.zeros((2, 2, 2), np.uint8))


if __name__ == "__main__":
    unittest.main()
