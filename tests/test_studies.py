"""Tests for the comparison studies, decision rule and extra noise models."""
import unittest

import cv2
import numpy as np
import pandas as pd

from src import studies
from src.data import degrade
from src.enhancement import contrast_stretch
from src.evaluate import summarize_noise_robustness
from src.frequency import frequency_filter
from src.morphology import (
    component_table, inspection_decision, open_close, remove_small
)
from src.numpy_ops import (
    numpy_contrast_stretch, numpy_erode, numpy_median_filter_reflect
)
from src.pipeline import run_pipeline
from src.pipeline_fast import run_pipeline_fast
from src.profiling import profile_pipeline
from src.restoration import restore
from src.segmentation import combine_edges
from src.select_final import choose


class StudyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.noise = rng.integers(0, 256, (60, 80), dtype=np.uint8)
        gray = np.full((60, 80), 180, np.uint8)
        gray[28:32, 5:75] = 60
        self.gray = degrade(gray, "gaussian", 5, 1)
        self.truth = np.zeros((60, 80), np.uint8)
        self.truth[28:32, 5:75] = 1
        self.samples = [("a.jpg", self.gray, self.truth)]

    def test_every_noise_model_is_seeded_and_grows_with_level(self):
        for noise in studies.NOISES:
            with self.subTest(noise=noise):
                first = degrade(self.gray, noise, 10, 3)
                np.testing.assert_array_equal(
                    first, degrade(self.gray, noise, 10, 3))
                errors = [np.mean((degrade(self.gray, noise, level, 3)
                                   .astype(float) - self.gray) ** 2)
                          for level in (10, 20, 30)]
                self.assertEqual(errors, sorted(errors))

    def test_numpy_operations_match_library_on_random_image(self):
        low_range = (self.noise // 2 + 30).astype(np.uint8)
        np.testing.assert_array_equal(
            numpy_contrast_stretch(low_range),
            cv2.normalize(low_range, None, 0, 255, cv2.NORM_MINMAX))
        np.testing.assert_array_equal(
            numpy_median_filter_reflect(self.noise, 3),
            cv2.medianBlur(self.noise, 3))
        mask = (self.noise > 60).astype(np.uint8)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        np.testing.assert_array_equal(numpy_erode(mask, cross),
                                      cv2.erode(mask, cross))

    def test_restoration_median_matches_library_with_same_border(self):
        padded = cv2.copyMakeBorder(self.noise, 1, 1, 1, 1,
                                    cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(
            restore(self.noise, "median", 3),
            cv2.medianBlur(padded, 3)[1:-1, 1:-1])

    def test_negative_threshold_selects_the_same_pixels(self):
        rows = pd.DataFrame(studies.enhancement_study(self.samples))
        pair = rows[rows.method.isin(["none", "negative"])]
        self.assertEqual(
            pair[pair.segmenter == "global_127"]["IoU"].nunique(), 1)

    def test_spatial_gaussian_matches_frequency_gaussian_inside(self):
        smooth = cv2.GaussianBlur(self.noise, (0, 0), 3)
        spectral, _, _ = frequency_filter(smooth, "gaussian_low", 12)
        spatial = studies.equivalent_gaussian(smooth, 12)
        inner = (slice(12, -12), slice(12, -12))
        difference = np.abs(spectral[inner].astype(int)
                            - spatial[inner].astype(int))
        self.assertLessEqual(int(difference.max()), 2)

    def test_edge_modes(self):
        base = np.zeros((20, 20), np.uint8)
        base[5, 5] = 1
        edges = np.zeros((20, 20), np.uint8)
        edges[5, 6] = edges[15, 15] = 1
        self.assertEqual(int(combine_edges(base, edges, "union").sum()), 3)
        self.assertEqual(int(combine_edges(base, edges, "gated").sum()), 2)
        self.assertEqual(int(combine_edges(base, edges, "none").sum()), 1)
        with self.assertRaises(ValueError):
            combine_edges(base, edges, "other")

    def test_all_candidates_run_and_profile_identically(self):
        for pipeline, config in studies.CANDIDATES:
            with self.subTest(pipeline=pipeline, config=config):
                expected, _, _ = run_pipeline(self.gray, pipeline, config)
                actual, _, _, _ = profile_pipeline(self.gray, pipeline, config)
                np.testing.assert_array_equal(actual, expected)

    def test_fast_path_refuses_other_variants(self):
        with self.assertRaises(ValueError):
            run_pipeline_fast(self.gray, {"edge_mode": "gated"})

    def test_components_and_decision(self):
        mask = self.truth.copy()
        mask[2, 2] = 1
        self.assertEqual(len(component_table(mask)), 2)
        self.assertEqual(int(remove_small(mask, 5).sum()),
                         int(self.truth.sum()))
        result = inspection_decision(mask)
        self.assertEqual(result["decision"], "inspect")
        self.assertEqual((result["longest_x"], result["longest_width"]),
                         (5, 70))
        empty = inspection_decision(np.zeros((9, 9), np.uint8))
        self.assertEqual(empty["decision"], "no long crack found")
        self.assertEqual(empty["components"], 0)

    def test_opening_and_closing_order_matters(self):
        mask = np.zeros((9, 15), np.uint8)
        mask[3:6, 1:6] = mask[3:6, 7:13] = 1
        mask[0, 0] = 1
        self.assertFalse(np.array_equal(
            open_close(self.noise > 128, 3, "rect", "open_close"),
            open_close(self.noise > 128, 3, "rect", "close_open")))
        self.assertEqual(open_close(mask, 3, "rect")[4, 6], 1)

    def test_remaining_studies_return_rows(self):
        self.assertEqual(len(studies.ranking_study(self.samples)),
                         2 + len(studies.CANDIDATES))
        self.assertEqual(len(studies.detector_study(self.samples)), 8)
        self.assertEqual(len(studies.frequency_study(self.samples)), 12)
        self.assertEqual(len(studies.resolution_study(self.samples)), 16)
        self.assertEqual(
            len(studies.restoration_study(self.samples, (10,), (1,))), 32)
        self.assertEqual(len(studies.morphology_study(self.samples)), 21)

    def test_noise_summary_separates_seed_and_image_spread(self):
        rows = [{"pipeline": "B", "noise": "gaussian", "level": 10,
                 "seed": seed, "IoU": image + seed / 100, "precision": 0.5,
                 "recall": 0.5, "time_s": 0.1}
                for image in (0.2, 0.6) for seed in (1, 2, 3)]
        summary = summarize_noise_robustness(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(summary["std_over_seeds"], 0.01)
        self.assertGreater(summary["std_over_images"], 0.2)

    def test_selection_ignores_baselines_and_takes_best_pipeline(self):
        names = [f"{p} | {studies.describe(c)}" for p, c in studies.CANDIDATES]
        ranking = pd.DataFrame({
            "method": ["baseline | fixed threshold 127"] + names,
            "mean_IoU": [0.9] + [0.1] * len(names), "images": 1})
        target = studies.CANDIDATES.index(("C", studies.BEST_C))
        ranking.loc[target + 1, "mean_IoU"] = 0.5
        name, config, _ = choose(ranking)
        self.assertEqual((name, config), ("C", studies.BEST_C))

    def test_contrast_stretch_reaches_full_range(self):
        result = contrast_stretch(self.gray)
        self.assertEqual((int(result.min()), int(result.max())), (0, 255))


if __name__ == "__main__":
    unittest.main()
