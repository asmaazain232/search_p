
import cv2
import numpy as np
from pathlib import Path

from letter_recognition.template_builder import (
    normalize_character,
    TEMPLATE_DIR,
    TEMPLATE_SIZE,
    LETTERS,
    FONTS
)


# ==========================================
# 1. Letter Reader Class
# ==========================================

class LetterReader:

    def __init__(self, template_dir=TEMPLATE_DIR):

        self.template_dir = Path(template_dir)

        self.templates = {}

        self.load_templates()


    # ======================================
    # 2. Load All Templates
    # ======================================

    def load_templates(self):

        if not self.template_dir.exists():
            raise FileNotFoundError(
                f"Template directory not found: "
                f"{self.template_dir}"
            )

        for letter in LETTERS:

            for font_name in FONTS:

                filename = f"{letter}_{font_name}.png"

                image_path = (
                    self.template_dir
                    / letter
                    / filename
                )

                template = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if template is None:
                    raise FileNotFoundError(
                        f"Missing template: {image_path}"
                    )

                if template.shape != (
                    TEMPLATE_SIZE,
                    TEMPLATE_SIZE
                ):
                    raise ValueError(
                        f"Invalid template size: {filename}"
                    )

                self.templates[
                    (letter, font_name)
                ] = template

        expected = len(LETTERS) * len(FONTS)

        if len(self.templates) != expected:
            raise ValueError(
                f"Expected {expected} templates, "
                f"loaded {len(self.templates)}"
            )

        print(
            f"Loaded {len(self.templates)} templates successfully."
        )


    # ======================================
    # 3. Preprocess Cell
    # ======================================

    def preprocess_cell(self, cell_image):

        normalized = normalize_character(
            cell_image,
            output_size=TEMPLATE_SIZE
        )

        return normalized


    # ======================================
    # 4. Calculate Similarity
    # ======================================

    def calculate_similarity(self, cell, template):

        result = cv2.matchTemplate(
            cell,
            template,
            cv2.TM_CCOEFF_NORMED
        )

        similarity = float(result[0, 0])

        return similarity


    # ======================================
    # 5. Recognize Single Cell
    # ======================================

    def recognize_cell(self, cell_image, top_k=3):

        if cell_image is None or cell_image.size == 0:
            raise ValueError("Invalid cell image!")

        if top_k <= 0 or top_k > len(LETTERS):
            raise ValueError("Invalid top_k value!")

        processed_cell = self.preprocess_cell(
            cell_image
        )

        # Store best score for each letter
        letter_scores = {}

        for (letter, font_name), template in self.templates.items():

            similarity = self.calculate_similarity(
                processed_cell,
                template
            )

            # Keep the best matching font for each letter
            if (
                letter not in letter_scores
                or similarity > letter_scores[letter]["score"]
            ):

                letter_scores[letter] = {
                    "letter": letter,
                    "score": similarity,
                    "confidence": max(0.0, similarity),
                    "font": font_name
                }

        # Sort letters by similarity
        ranked_candidates = sorted(
            letter_scores.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_candidates[:top_k]


    # ======================================
    # 6. Display Results
    # ======================================

    def print_results(self, candidates):

        print("\nTop Candidates:")
        print("--------------------------------")

        for index, candidate in enumerate(
            candidates,
            start=1
        ):

            print(
                f"{index}. "
                f"Letter: {candidate['letter']} | "
                f"Similarity: {candidate['score']:.3f} | "
                f"Confidence: {candidate['confidence']:.3f} | "
                f"Font: {candidate['font']}"
            )


# ==========================================
# 7. Main Test
# ==========================================

if __name__ == "__main__":

    reader = LetterReader()

    test_image = cv2.imread(
        str(
            Path(__file__).resolve().parent
            / "results"
            / "cells"
            / "cell_r0_c0.png"
        )
    )

    if test_image is None:
        raise FileNotFoundError(
            "Test cell image not found!"
        )

    candidates = reader.recognize_cell(
        test_image,
        top_k=3
    )

    reader.print_results(candidates)
