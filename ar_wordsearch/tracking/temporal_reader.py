import cv2
import numpy as np


# ==========================================
# 1. Temporal Letter Voter
# ==========================================

class TemporalLetterVoter:
    """
    Decide every cell letter by voting over several frames.

    Each observation adds the confidence of the cell as a vote for the
    letter of that cell. A letter is committed when it has enough
    observations and enough vote share. Covered (occluded) cells are
    not voted and keep their previous letter.
    """

    def __init__(
        self,
        rows,
        columns,
        min_votes=3,
        vote_threshold=0.6,
        min_stability=0.5,
        decay=0.85
    ):

        if rows <= 0 or columns <= 0:
            raise ValueError("rows and columns must be positive!")

        if min_votes < 1:
            raise ValueError("min_votes must be at least 1!")

        if not 0 < vote_threshold <= 1:
            raise ValueError("vote_threshold must be in (0, 1]!")

        if not 0 <= min_stability <= 1:
            raise ValueError("min_stability must be in [0, 1]!")

        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]!")

        self.rows = rows
        self.columns = columns
        self.min_votes = min_votes
        self.vote_threshold = vote_threshold
        self.min_stability = min_stability
        self.decay = decay

        self.reset()

    # --------------------------------------
    # Reset all votes
    # --------------------------------------

    def reset(self):

        self.votes = [
            [{} for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        self.observations = [
            [0 for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        self.committed = [
            ["" for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        self.total_observations = 0

    # --------------------------------------
    # Add one frame of readings
    # --------------------------------------

    def observe(self, cell_results, occluded_mask=None, weight_by_confidence=True):

        accepted = 0

        # Old votes lose a little weight, so a new paper or a corrected
        # letter can win the vote in a few frames.
        if self.decay < 1.0:
            for row_votes in self.votes:
                for cell_votes in row_votes:
                    for letter in cell_votes:
                        cell_votes[letter] *= self.decay

        for cell in cell_results:

            row = cell["row"]
            col = cell["col"]

            if not (0 <= row < self.rows and 0 <= col < self.columns):
                continue

            if occluded_mask is not None and occluded_mask[row][col]:
                continue

            letter = str(cell.get("letter", "")).strip().upper()

            if not letter:
                continue

            weight = 1.0

            if weight_by_confidence:
                weight = max(0.05, float(cell.get("confidence", 0.0)))

            cell_votes = self.votes[row][col]
            cell_votes[letter] = cell_votes.get(letter, 0.0) + weight
            self.observations[row][col] += 1
            accepted += 1

        if accepted > 0:
            self.total_observations += 1

        return accepted

    # --------------------------------------
    # Read votes of one cell
    # --------------------------------------

    def get_cell_votes(self, row, col):

        cell_votes = self.votes[row][col]
        total = sum(cell_votes.values())

        if total <= 0:
            return {
                "letter": "",
                "stability": 0.0,
                "observations": 0,
                "votes": {}
            }

        best_letter = max(cell_votes, key=cell_votes.get)
        stability = cell_votes[best_letter] / total

        return {
            "letter": best_letter,
            "stability": round(float(stability), 4),
            "observations": self.observations[row][col],
            "votes": {
                letter: round(float(value), 3)
                for letter, value in cell_votes.items()
            }
        }

    # --------------------------------------
    # Build the proposed matrix
    # --------------------------------------

    def propose(self, occluded_mask=None):
        """
        Return the best letter for every cell without changing the
        committed matrix.
        """

        letters = [
            ["" for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        stability = [
            [0.0 for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        for row in range(self.rows):
            for col in range(self.columns):

                info = self.get_cell_votes(row, col)
                letters[row][col] = info["letter"]
                stability[row][col] = info["stability"]

        return letters, stability

    # --------------------------------------
    # Set the first committed matrix (after READ)
    # --------------------------------------

    def set_committed(self, letters):

        if len(letters) != self.rows or len(letters[0]) != self.columns:
            raise ValueError("Letters matrix size does not match voter!")

        self.committed = [
            [str(letters[row][col]).strip().upper() for col in range(self.columns)]
            for row in range(self.rows)
        ]

        return self.get_committed()

    # --------------------------------------
    # Commit stable letters
    # --------------------------------------

    def commit(self, occluded_mask=None, force=False):
        """
        Update the committed matrix from the votes.

        A cell changes only when:
        - it is not occluded,
        - it has at least min_votes observations,
        - the top letter has vote share >= vote_threshold
          and the cell stability >= min_stability,
        or force=True (used for the first READ frame).

        Cells that are occluded or not stable keep the previous letter.
        """

        changed_cells = []
        stable_cells = 0

        for row in range(self.rows):
            for col in range(self.columns):

                if occluded_mask is not None and occluded_mask[row][col]:
                    continue

                info = self.get_cell_votes(row, col)

                if not info["letter"]:
                    continue

                is_stable = (
                    info["observations"] >= self.min_votes
                    and info["stability"] >= self.vote_threshold
                    and info["stability"] >= self.min_stability
                )

                if is_stable:
                    stable_cells += 1

                if force or is_stable:

                    if info["letter"] != self.committed[row][col]:
                        changed_cells.append({
                            "row": row,
                            "col": col,
                            "old": self.committed[row][col],
                            "new": info["letter"],
                            "stability": info["stability"],
                            "observations": info["observations"]
                        })
                        self.committed[row][col] = info["letter"]

        return {
            "letters": self.get_committed(),
            "changed": len(changed_cells) > 0,
            "changed_cells": changed_cells,
            "stable_cells": stable_cells
        }

    def get_committed(self):

        return [
            [self.committed[row][col] for col in range(self.columns)]
            for row in range(self.rows)
        ]

    def get_stability_matrix(self, occluded_mask=None):

        stability = [
            [0.0 for _ in range(self.columns)]
            for _ in range(self.rows)
        ]

        _, stability = self.propose(occluded_mask)

        return stability


# ==========================================
# 2. Paper Swap Detector
# ==========================================

class PaperSwapDetector:
    """
    Detect that a different paper now replaces the tracked paper.

    Two checks:
    1. Letter matrix: if many cells differ from the reference matrix,
       the paper is different.
    2. Grid image: normalized correlation between the reference warped
       grid and the current warped grid.
    """

    def __init__(
        self,
        mismatch_ratio=0.5,
        min_cells=20,
        image_correlation_threshold=0.35
    ):

        if not 0 < mismatch_ratio <= 1:
            raise ValueError("mismatch_ratio must be in (0, 1]!")

        if not -1 <= image_correlation_threshold <= 1:
            raise ValueError("image_correlation_threshold must be in [-1, 1]!")

        self.mismatch_ratio = mismatch_ratio
        self.min_cells = min_cells
        self.image_correlation_threshold = image_correlation_threshold

        self.reference_letters = None
        self.reference_image = None

    # --------------------------------------
    # Store the reference paper
    # --------------------------------------

    def set_reference(self, letters, warped_grid=None):

        self.reference_letters = [
            [str(letter).strip().upper() for letter in row]
            for row in letters
        ]

        if warped_grid is not None:
            self.reference_image = self._small_gray(warped_grid)
        else:
            self.reference_image = None

    # --------------------------------------
    # Helpers
    # --------------------------------------

    @staticmethod
    def _small_gray(image):

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

        return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)

    # --------------------------------------
    # Compare letter matrices
    # --------------------------------------

    def compare_letters(self, current_letters):

        if self.reference_letters is None:
            raise ValueError("Reference letters are not set!")

        reference = self.reference_letters

        if (
            len(reference) != len(current_letters)
            or len(reference[0]) != len(current_letters[0])
        ):
            return {
                "swapped": True,
                "reason": "grid_size_changed",
                "mismatch_ratio": 1.0,
                "different_cells": len(reference) * len(reference[0])
            }

        different = 0

        for row in range(len(reference)):
            for col in range(len(reference[0])):
                if reference[row][col] != current_letters[row][col]:
                    different += 1

        total = len(reference) * len(reference[0])
        ratio = different / total if total > 0 else 0.0

        swapped = (
            total >= self.min_cells
            and ratio >= self.mismatch_ratio
        )

        return {
            "swapped": bool(swapped),
            "reason": "letters_different" if swapped else "same_paper",
            "mismatch_ratio": round(float(ratio), 4),
            "different_cells": different
        }

    # --------------------------------------
    # Compare warped grid images
    # --------------------------------------

    def compare_images(self, current_warped):

        if self.reference_image is None:
            return None

        current = self._small_gray(current_warped)

        a = self.reference_image - self.reference_image.mean()
        b = current - current.mean()

        denominator = float(
            np.sqrt((a * a).sum() * (b * b).sum())
        )

        if denominator == 0:
            correlation = 0.0
        else:
            correlation = float((a * b).sum() / denominator)

        return {
            "correlation": round(correlation, 4),
            "swapped": bool(correlation < self.image_correlation_threshold)
        }

    # --------------------------------------
    # Full check
    # --------------------------------------

    def detect(self, current_letters, current_warped=None):

        result = self.compare_letters(current_letters)

        if current_warped is not None and self.reference_image is not None:
            image_result = self.compare_images(current_warped)
            result["image_correlation"] = image_result["correlation"]

            # A very different image only supports a swap when the
            # letters also changed. A rotated or blurred view of the
            # same paper has almost the same letters, so it is not a swap.
            if image_result["swapped"] and result["mismatch_ratio"] >= 0.2:
                result["swapped"] = True
                result["reason"] = "grid_image_different"

        return result

    def reset(self):
        self.reference_letters = None
        self.reference_image = None
