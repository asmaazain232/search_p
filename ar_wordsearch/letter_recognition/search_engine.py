from pathlib import Path


# ==========================================
# 1. Configuration
# ==========================================

DIRECTIONS = (
    ("right", 0, 1),
    ("left", 0, -1),
    ("down", 1, 0),
    ("up", -1, 0),
    ("down_right", 1, 1),
    ("down_left", 1, -1),
    ("up_right", -1, 1),
    ("up_left", -1, -1),
)


# ==========================================
# 2. Load Words From Text File
# ==========================================

def load_words(path):
    """
    Load words from a text file.
    One word per line. Empty lines are ignored.
    Words are returned in upper case.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Words file not found: {path}")

    words = []

    with open(path, "r", encoding="utf-8-sig") as file:

        for line in file:
            word = line.strip().upper()
            if word:
                words.append(word)

    if not words:
        raise ValueError(f"No words found in: {path}")

    return words


# ==========================================
# 3. Convert Letter Matrix
# ==========================================

def normalize_letter_matrix(letters):
    """
    Accept a list of strings ("PYTHON") or a list of letter lists
    ([["P", "Y"], ...]) and return a clean list of letter lists.
    """

    if letters is None or len(letters) == 0:
        raise ValueError("Letter matrix is empty!")

    grid = []

    for row in letters:

        if isinstance(row, str):
            grid.append([letter.upper() for letter in row])
        else:
            grid.append([str(letter).strip().upper() for letter in row])

    if len(grid[0]) == 0:
        raise ValueError("Letter matrix has no columns!")

    columns = len(grid[0])

    for row in grid:
        if len(row) != columns:
            raise ValueError(
                "All rows of the letter matrix must have the same length!"
            )

    return grid


# ==========================================
# 4. Search Engine Class
# ==========================================

class SearchEngine:
    """
    Search words in the eight directions of a letter matrix.
    Returns, for every word, the start cell, the direction and the
    full list of cells.
    """

    def __init__(self, directions=DIRECTIONS):

        self.directions = tuple(directions)

        if len(self.directions) != 8:
            raise ValueError("Search engine needs eight directions!")

    # --------------------------------------
    # Build the path of a word
    # --------------------------------------

    def get_path(self, rows, columns, start_row, start_col,
                 delta_row, delta_col, length):
        """
        Return the list of cells of a word from a start cell and a
        direction. Return None if the path leaves the grid.
        """

        end_row = start_row + delta_row * (length - 1)
        end_col = start_col + delta_col * (length - 1)

        if not (0 <= end_row < rows and 0 <= end_col < columns):
            return None

        return [
            (
                start_row + delta_row * step,
                start_col + delta_col * step
            )
            for step in range(length)
        ]

    # --------------------------------------
    # Build result dictionary
    # --------------------------------------

    @staticmethod
    def build_result(
        word,
        found,
        doubtful=False,
        cells=None,
        direction=None,
        delta_row=None,
        delta_col=None,
        substitutions=None
    ):

        cells = list(cells) if cells else []

        return {
            "word": word,
            "found": bool(found),
            "doubtful": bool(doubtful),
            "start": cells[0] if cells else None,
            "end": cells[-1] if cells else None,
            "direction": direction,
            "direction_vector": (
                (delta_row, delta_col) if direction is not None else None
            ),
            "cells": cells,
            "substitutions": list(substitutions) if substitutions else []
        }

    # --------------------------------------
    # Exact search for one word
    # --------------------------------------

    def find_exact(self, grid, word):

        rows = len(grid)
        columns = len(grid[0])
        length = len(word)

        for row in range(rows):
            for col in range(columns):

                if grid[row][col] != word[0]:
                    continue

                for name, delta_row, delta_col in self.directions:

                    path = self.get_path(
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

                    if all(
                        grid[cell_row][cell_col] == word[index]
                        for index, (cell_row, cell_col) in enumerate(path)
                    ):

                        return self.build_result(
                            word=word,
                            found=True,
                            doubtful=False,
                            cells=path,
                            direction=name,
                            delta_row=delta_row,
                            delta_col=delta_col
                        )

        return None

    # --------------------------------------
    # Search one word
    # --------------------------------------

    def search_word(self, grid, word, candidates=None,
                    tolerant_search=None):

        word = str(word).strip().upper()

        if not word:
            raise ValueError("Word is empty!")

        exact_result = self.find_exact(grid, word)

        if exact_result is not None:
            return exact_result

        # Tolerant search is used only when an exact search fails
        # and cell candidates are available.
        if candidates is not None:

            if tolerant_search is None:
                from letter_recognition.tolerant_search import TolerantSearch
                tolerant_search = TolerantSearch(self)

            tolerant_result = tolerant_search.find(
                grid,
                word,
                candidates
            )

            if tolerant_result is not None:
                return tolerant_result

        return self.build_result(word=word, found=False)

    # --------------------------------------
    # Search all words
    # --------------------------------------

    def search(self, letters, words, candidates=None):
        """
        Search every word in the letter matrix.

        Parameters:
            letters: 2D letter matrix (list of strings or letter lists).
            words: list of words.
            candidates: optional 2D grid of cell dictionaries with
                        recognized candidates. Enables tolerant search.

        Returns:
            List of result dictionaries, one per word.
        """

        grid = normalize_letter_matrix(letters)

        if candidates is not None:

            if len(candidates) != len(grid):
                raise ValueError(
                    "Candidates grid rows do not match letter matrix!"
                )

            for row_index, row in enumerate(candidates):
                if len(row) != len(grid[0]):
                    raise ValueError(
                        f"Candidates grid row {row_index} has wrong length!"
                    )

        tolerant_search = None

        if candidates is not None:
            from letter_recognition.tolerant_search import TolerantSearch
            tolerant_search = TolerantSearch(self)

        results = []

        for word in words:

            clean_word = str(word).strip().upper()

            if not clean_word:
                continue

            results.append(
                self.search_word(
                    grid,
                    clean_word,
                    candidates=candidates,
                    tolerant_search=tolerant_search
                )
            )

        return results

    # --------------------------------------
    # Summary
    # --------------------------------------

    @staticmethod
    def summarize(results):

        exact = [item["word"] for item in results
                 if item["found"] and not item["doubtful"]]

        doubtful = [item["word"] for item in results
                    if item["found"] and item["doubtful"]]

        missing = [item["word"] for item in results
                   if not item["found"]]

        return {
            "exact": exact,
            "doubtful": doubtful,
            "missing": missing
        }

