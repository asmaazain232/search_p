"""Unit tests for T5 AR projection components."""

import unittest

import cv2
import numpy as np

from ar_projection import OverlayRenderer, PerspectiveProjector, StatusBar, ARCompositor


class TestOverlayRenderer(unittest.TestCase):

    def setUp(self):
        self.renderer = OverlayRenderer(alpha=0.8)

    def test_found_word_draws_a_line(self):
        results = [{
            "word": "CAT", "found": True, "doubtful": False,
            "cells": [(1, 0), (1, 1), (1, 2)]
        }]
        overlay, alpha, colors = self.renderer.render(
            300, 3, 3, results
        )
        self.assertEqual(overlay.shape, (300, 300, 3))
        self.assertGreater(int(np.count_nonzero(alpha)), 0)
        self.assertIn("CAT", colors)

    def test_missing_word_is_not_drawn(self):
        results = [{
            "word": "DOG", "found": False, "cells": []
        }]
        overlay, alpha, _ = self.renderer.render(300, 3, 3, results)
        self.assertEqual(int(np.count_nonzero(alpha)), 0)
        self.assertEqual(int(np.count_nonzero(overlay)), 0)

    def test_occluded_cell_breaks_the_line(self):
        results = [{
            "word": "CAT", "found": True, "doubtful": False,
            "cells": [(1, 0), (1, 1), (1, 2)]
        }]
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        _, alpha, _ = self.renderer.render(
            300, 3, 3, results, occlusion_mask=mask
        )
        # The center of the covered cell must not receive the word line.
        self.assertEqual(int(alpha[150, 150]), 0)


class TestPerspectiveProjector(unittest.TestCase):

    def test_identity_projection_keeps_dimensions_and_draws(self):
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        overlay = np.zeros_like(frame)
        alpha = np.zeros((300, 300), dtype=np.uint8)
        cv2.line(overlay, (30, 150), (270, 150), (0, 255, 0), 10)
        cv2.line(alpha, (30, 150), (270, 150), 200, 10)
        result = PerspectiveProjector().composite(
            frame, overlay, alpha, np.eye(3, dtype=np.float64)
        )
        self.assertEqual(result.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(result)), 0)

    def test_missing_homography_returns_copy(self):
        frame = np.full((80, 100, 3), 50, dtype=np.uint8)
        overlay = np.zeros_like(frame)
        alpha = np.zeros((80, 100), dtype=np.uint8)
        result = PerspectiveProjector().composite(frame, overlay, alpha, None)
        np.testing.assert_array_equal(result, frame)
        self.assertIsNot(result, frame)


class TestStatusAndIntegration(unittest.TestCase):

    def test_status_bar_returns_frame(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        result = StatusBar().draw(
            frame,
            {"exact": ["CAT"], "doubtful": [], "missing": ["DOG"]},
            state="TRACK",
            fps=20.0
        )
        self.assertEqual(result.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(result)), 0)

    def test_compositor_projects_word_overlay(self):
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        result = {
            "state": "TRACK",
            "has_grid": True,
            "read_rows": 3,
            "read_columns": 3,
            "rotation": 0,
            "results": [{
                "word": "CAT", "found": True, "doubtful": False,
                "cells": [(1, 0), (1, 1), (1, 2)]
            }],
            "occlusion_mask": np.zeros((3, 3), dtype=bool),
            "found": {"exact": ["CAT"], "doubtful": [], "missing": []}
        }
        output = ARCompositor().draw(
            frame, result, np.eye(3), fps=20.0, warp_size=300
        )
        self.assertEqual(output.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(output)), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
