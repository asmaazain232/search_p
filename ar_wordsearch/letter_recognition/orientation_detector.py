import numpy as np


class OrientationResolver:
    """
    Find the correct orientation of the warped grid.

    The warped grid is tried in the four rotations (0, 90, 180, 270 degrees).
    For every rotation the letters are read and the words are searched.
    The correct orientation is the one that finds the most words, not the
    one with the highest confidence alone. Letters like N, S, Z, H, O and X
    look similar after a 180 degree rotation, but the found words tell the
    difference.
    """

    def __init__(self, reader, search_engine):

        if reader is None:
            raise ValueError("Letter reader is None!")

        if search_engine is None:
            raise ValueError("Search engine is None!")

        self.reader = reader
        self.search_engine = search_engine

    def resolve(self, warped_grid, rows, cols, words):

        if warped_grid is None:
            raise ValueError("Warped grid image is None!")

        if rows <= 0 or cols <= 0:
            raise ValueError("Rows and columns must be positive!")

        trials = []
        best = None

        for rotation in range(4):

            # Rotate the warped grid clockwise by rotation * 90 degrees
            rotated_image = np.rot90(warped_grid, k=-rotation).copy()

            if rotation % 2 == 0:
                rotated_rows, rotated_cols = rows, cols
            else:
                rotated_rows, rotated_cols = cols, rows

            _, cell_results = self.reader.read_grid(
                rotated_image,
                rotated_rows,
                rotated_cols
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
