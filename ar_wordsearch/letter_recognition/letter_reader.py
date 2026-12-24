
import cv2
import numpy as np
from pathlib import Path

from letter_recognition.template_builder import (
    normalize_character,
    normalize_camera_cell,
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

        self._fast_matrix = None
        self._fast_letters = None
        self._fast_fonts = None

        self._prepare_fast_matcher()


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
    # 3.b Fast Matcher (Used By T4)
    # ======================================

    def _prepare_fast_matcher(self):
        """
        Stack all templates once in one normalized matrix, so the
        normalized correlation (TM_CCOEFF_NORMED) for every cell is
        computed with one matrix multiply instead of 104 matchTemplate
        calls.
        """

        keys = list(self.templates.keys())

        matrix = np.stack([
            self.templates[key].astype(np.float32).ravel()
            for key in keys
        ])

        matrix -= matrix.mean(axis=1, keepdims=True)

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        self._fast_matrix = matrix / norms
        self._fast_letters = [key[0] for key in keys]
        self._fast_fonts = [key[1] for key in keys]

    def recognize_cell_fast(self, cell_image, top_k=3):
        """
        Fast recognition for live frames (T4).
        It uses normalize_camera_cell and the prepared template matrix.
        """

        if cell_image is None or cell_image.size == 0:
            raise ValueError("Invalid cell image!")

        if top_k <= 0 or top_k > len(LETTERS):
            raise ValueError("Invalid top_k value!")

        processed = normalize_camera_cell(
            cell_image,
            output_size=TEMPLATE_SIZE
        )

        vector = processed.astype(np.float32).ravel()
        vector -= vector.mean()

        norm = float(np.linalg.norm(vector))

        if norm <= 0.0:
            scores = np.zeros(len(self._fast_letters), dtype=np.float32)
        else:
            scores = self._fast_matrix @ (vector / norm)

        best = {}

        for index, score in enumerate(scores.tolist()):

            letter = self._fast_letters[index]

            if letter not in best or score > best[letter]["score"]:

                best[letter] = {
                    "letter": letter,
                    "score": float(score),
                    "confidence": max(0.0, float(score)),
                    "font": self._fast_fonts[index]
                }

        ranked = sorted(
            best.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked[:top_k]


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
