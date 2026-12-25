import numpy as np

from letter_recognition.cell_extractor import extract_cells


class OrientationResolver:
    """
    Find the correct orientation of the warped grid.

    The warped grid is tried in the four rotations (0, 90, 180, 270 degrees).
    For every rotation the letters are read and the words are searched.
    The correct orientation is the one that finds the most words, not the
    one with the highest confidence alone. Letters like N, S, Z, H, O and X
    look similar after a 180 degree rotation, but the found words tell the
    difference.

    An optional occlusion mask can be passed (used by T4): covered cells
    are skipped and a cell that cannot be read does not stop the reading.
    """

    def __init__(self, reader, search_engine):

        if reader is None:
            raise ValueError("Letter reader is None!")

        if search_engine is None:
            raise ValueError("Search engine is None!")

        self.reader = reader
        self.search_engine = search_engine

    @staticmethod
    def _empty_cell_result(row, col):

        return {
            "row": row,
            "col": col,
            "letter": "",
            "confidence": 0.0,
            "similarity": 0.0,
            "candidates": []
        }

    def _read_cells_with_mask(self, image, rows, cols, mask):
        """
        Read cells of a rotated grid, skipping covered or unreadable cells.
        """

        letter_reader = getattr(self.reader, "letter_reader", None)

        recognize = getattr(
            letter_reader,
            "recognize_cell_fast",
            None
        )

        if recognize is None:
            recognize = getattr(letter_reader, "recognize_cell", None)

        if recognize is None:
            raise ValueError("Reader has no cell recognizer!")

        cell_results = []

        for cell in extract_cells(image, rows, cols):

            row = cell["row"]
            col = cell["col"]

            if mask[row][col]:
                cell_results.append(
                    self._empty_cell_result(row, col)
                )
                continue

            try:
                candidates = recognize(cell["image"], top_k=3)
            except ValueError:
                candidates = []

            if not candidates:
                cell_results.append(
                    self._empty_cell_result(row, col)
                )
                continue

            best = candidates[0]

            cell_results.append({
                "row": row,
                "col": col,
                "letter": best["letter"],
                "confidence": best["confidence"],
                "similarity": best["score"],
                "candidates": candidates
            })

        return cell_results

    def resolve(self, warped_grid, rows, cols, words, mask=None):

        if warped_grid is None:
            raise ValueError("Warped grid image is None!")

        if rows <= 0 or cols <= 0:
            raise ValueError("Rows and columns must be positive!")

        if mask is not None:
            mask = np.asarray(mask, dtype=bool)

            if mask.shape != (rows, cols):
                raise ValueError("Mask shape must match the grid size!")

        trials = []
        best = None

        for rotation in range(4):

            # Rotate the warped grid clockwise by rotation * 90 degrees
            rotated_image = np.rot90(warped_grid, k=-rotation).copy()

            if rotation % 2 == 0:
                rotated_rows, rotated_cols = rows, cols
            else:
                rotated_rows, rotated_cols = cols, rows

            if mask is None:

                _, cell_results = self.reader.read_grid(
                    rotated_image,
                    rotated_rows,
                    rotated_cols
                )

            else:

                rotated_mask = np.rot90(mask, k=-rotation).copy()

                cell_results = self._read_cells_with_mask(
                    rotated_image,
                    rotated_rows,
                    rotated_cols,
                    rotated_mask
                )

            cell_grid = self.reader.to_cell_matrix(
                cell_results,
                rotated_rows,
                rotated_cols
            )

            letters = self.reader.to_letter_matrix(cell_grid)

            results = self.search_engine.search(
                letters,
                words,
                candidates=cell_grid
            )

            exact_found = sum(
                1
                for result in results
                if result["found"] and not result["doubtful"]
            )

            doubtful_found = sum(
                1
                for result in results
                if result["doubtful"]
            )

            confidence_sum = sum(
                cell["confidence"]
                for row in cell_grid
                for cell in row
            )

            trial = {
                "rotation": rotation,
                "angle": rotation * 90,
                "exact_found": exact_found,
                "doubtful_found": doubtful_found,
                "confidence_sum": round(float(confidence_sum), 3),
                "cell_grid": cell_grid,
                "cell_results": cell_results,
                "letters": letters,
                "results": results
            }

            trials.append(trial)

            # Exact found words first, then fewer doubtful words,
            # then confidence as a last tie breaker.
            score = (
                exact_found,
                -doubtful_found,
                confidence_sum
            )

            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "trial": trial,
                    "rotated_image": rotated_image
                }

        best_trial = best["trial"]

        return {
            "rotation": best_trial["rotation"],
            "angle": best_trial["angle"],
            "rotated_image": best["rotated_image"],
            "cell_grid": best_trial["cell_grid"],
            "cell_results": best_trial["cell_results"],
            "letters": best_trial["letters"],
            "results": best_trial["results"],
            "exact_found": best_trial["exact_found"],
            "doubtful_found": best_trial["doubtful_found"],
            "trials": [
                {
                    "rotation": trial["rotation"],
                    "angle": trial["angle"],
                    "exact_found": trial["exact_found"],
                    "doubtful_found": trial["doubtful_found"],
                    "confidence_sum": trial["confidence_sum"]
                }
                for trial in trials
            ]
        }
