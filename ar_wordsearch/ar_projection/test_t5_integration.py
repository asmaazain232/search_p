"""End-to-end smoke test for T2-T5 using a static printed-grid sample.

Run from the repository root:
    python -m unittest ar_wordsearch.ar_projection.test_t5_integration -v
This repeats the same image to simulate a steady camera view long enough
for T4 to reach TRACK and for T5 to render the found words.
"""

import unittest
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = PROJECT_ROOT / "ar_wordsearch"
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from ar_wordsearch.letter_recognition.search_engine import load_words
from ar_wordsearch.tracking.pipeline import TrackingPipeline
from ar_wordsearch.ar_projection import ARCompositor
SAMPLE_IMAGE = PROJECT_ROOT / "test_images" / "snapshot_20261214_142156_532218.jpg"
WORDS_FILE = PROJECT_ROOT / "data" / "words" / "word.txt"


class TestT5Integration(unittest.TestCase):

    def test_t2_t3_t4_t5_on_static_grid(self):
        frame = cv2.imread(str(SAMPLE_IMAGE))
        self.assertIsNotNone(frame, f"Missing sample image: {SAMPLE_IMAGE}")
        words = load_words(WORDS_FILE)

        pipeline = TrackingPipeline(words)
        compositor = ARCompositor()
        output = None
        final_result = None

        # A stationary image repeated over frames simulates a steady camera.
        for index in range(35):
            result = pipeline.process_frame(frame.copy(), frame_index=index)
            H_from_warp = (
                pipeline.tracker.H_from_warp
                if pipeline.tracker.active
                else None
            )
            output = pipeline.draw_overlay(frame, result, fps=25.0)
            output = compositor.draw(
                output,
                result,
                H_from_warp=H_from_warp,
                fps=25.0,
                warp_size=pipeline.warp_size
            )
            final_result = result

        self.assertEqual(final_result["state"], "TRACK")
        self.assertGreaterEqual(pipeline.stats["reads"], 1)
        self.assertGreaterEqual(pipeline.stats["searches"], 1)
        self.assertIsNotNone(final_result)
        self.assertEqual(output.shape, frame.shape)
        self.assertTrue(final_result["results"])
        self.assertTrue(
            final_result["found"]["exact"] or final_result["found"]["doubtful"],
            "No words were found in the sample puzzle."
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
