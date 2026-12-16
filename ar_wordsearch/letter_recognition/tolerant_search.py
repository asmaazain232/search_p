from letter_recognition.search_engine import SearchEngine


# ==========================================
# 1. Tolerant Search Class
# ==========================================

class TolerantSearch:
    """
    Search a word with a small number of substitutions.

    A cell can be replaced by another candidate only when:
    - the cell has low confidence, and
    - the needed letter is one of the next candidates of the cell.

    Words found this way are marked as "doubtful".
    """

    def __init__(
        self,
        search_engine=None,
        max_substitutions=2,
        low_confidence_threshold=0.70,
        top_k=3
    ):

        if max_substitutions < 1:
            raise ValueError("max_substitutions must be at least 1!")

        if not 0 <= low_confidence_threshold <= 1:
            raise ValueError("low_confidence_threshold must be in [0, 1]!")

        if top_k < 2:
            raise ValueError("top_k must be at least 2!")

        self.search_engine = search_engine or SearchEngine()
        self.max_substitutions = max_substitutions
        self.low_confidence_threshold = low_confidence_threshold
        self.top_k = top_k

    # --------------------------------------
    # Read one cell
    # --------------------------------------

    @staticmethod
    def get_cell_info(candidates, row, col):

        if candidates is None:
            return None

        if row >= len(candidates) or col >= len(candidates[row]):
            return None

        return candidates[row][col]

    def get_alternatives(self, cell):

        if not cell:
            return []

        cell_candidates = cell.get("candidates", [])

        if len(cell_candidates) < 2:
            return []

        top_letter = cell_candidates[0]["letter"].upper()

        alternatives = []

        for candidate in cell_candidates[1:self.top_k]:

            letter = candidate["letter"].upper()

            if letter != top_letter and letter not in alternatives:
                alternatives.append(letter)

        return alternatives

    # --------------------------------------
    # Find word with substitutions
    # --------------------------------------

    def find(self, grid, word, candidates):
        """
        Return the best tolerant match for a word, or None.
        The match with the fewest substitutions wins.
        """

        rows = len(grid)
        columns = len(grid[0])
        length = len(word)

        best_result = None

        for row in range(rows):
            for col in range(columns):

                for name, delta_row, delta_col in self.search_engine.directions:

                    path = self.search_engine.get_path(
                        rows,
                        columns,
                        row,
                        col,
                        delta_row,
                        delta_col,
                        length
                    )

                    if path is None:
                        continue

                    substitutions = []
                    valid = True

                    for index, (cell_row, cell_col) in enumerate(path):

                        actual = grid[cell_row][cell_col]
                        target = word[index]

                        if actual == target:
                            continue

                        if len(substitutions) >= self.max_substitutions:
                            valid = False
                            break

                        cell = self.get_cell_info(
                            candidates,
                            cell_row,
                            cell_col
                        )

                        if cell is None:
                            valid = False
                            break

                        confidence = float(cell.get("confidence", 0.0))

                        if confidence > self.low_confidence_threshold:
                            valid = False
                            break

                        if target not in self.get_alternatives(cell):
                            valid = False
                            break

                        substitutions.append({
                            "row": cell_row,
                            "col": cell_col,
                            "actual": actual,
                            "replaced_with": target,
                            "confidence": confidence
                        })

                    if not valid:
                        continue

                    if not substitutions:
                        # Exact match is handled by SearchEngine.
                        continue

                    result = self.search_engine.build_result(
                        word=word,
                        found=True,
                        doubtful=True,
                        cells=path,
                        direction=name,
                        delta_row=delta_row,
                        delta_col=delta_col,
                        substitutions=substitutions
                    )

                    if (
                        best_result is None
                        or len(result["substitutions"])
                        < len(best_result["substitutions"])
                    ):
                        best_result = result

        return best_result
