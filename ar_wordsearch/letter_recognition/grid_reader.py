
from letter_recognition.letter_reader import LetterReader
from letter_recognition.cell_extractor import extract_cells


class GridReader:

    def __init__(self):
        self.letter_reader = LetterReader()

    # ======================================
    # 1. Read Complete Grid
    # ======================================

    def read_grid(self, warped_grid, rows, columns, top_k=3):

        if warped_grid is None:
            raise ValueError("Warped grid is None!")

        cells = extract_cells(
            warped_grid,
            rows,
            columns
        )

        recognized_grid = [
            [""] * columns
            for _ in range(rows)
        ]

        cell_results = []

        for cell in cells:

            row = cell["row"]
            col = cell["col"]

            candidates = self.letter_reader.recognize_cell(
                cell["image"],
                top_k=top_k
            )

            if not candidates:
                raise ValueError(
                    f"No candidates for cell ({row}, {col})"
                )

            best_candidate = candidates[0]

            recognized_grid[row][col] = (
                best_candidate["letter"]
            )

            cell_results.append({
                "row": row,
                "col": col,
                "letter": best_candidate["letter"],
                "confidence": best_candidate["confidence"],
                "similarity": best_candidate["score"],
                "candidates": candidates
            })

        return recognized_grid, cell_results

    # ======================================
    # 2. Convert Cell Results To Matrix
    # ======================================

    def to_cell_matrix(self, cell_results, rows, columns):

        if rows <= 0 or columns <= 0:
            raise ValueError("Rows and columns must be positive!")

        cell_grid = [
            [None] * columns
            for _ in range(rows)
        ]

        for cell in cell_results:

            row = cell["row"]
            col = cell["col"]

            if not (0 <= row < rows and 0 <= col < columns):
                raise ValueError(
                    f"Cell ({row}, {col}) is outside the grid!"
                )

            cell_grid[row][col] = cell

        for row in range(rows):
            for col in range(columns):
                if cell_grid[row][col] is None:
                    raise ValueError(
                        f"Missing cell at ({row}, {col})"
                    )

        return cell_grid

    # ======================================
    # 3. Convert Cell Grid To Letter Matrix
    # ======================================

    def to_letter_matrix(self, cell_grid):

        if cell_grid is None or len(cell_grid) == 0:
            raise ValueError("Cell grid is empty!")

        return [
            [cell["letter"] for cell in row]
            for row in cell_grid
        ]

    # ======================================
    # 4. Display Recognized Grid
    # ======================================

    def print_grid(self, grid):

        print("\n========== Recognized Grid ==========\n")

        for row in grid:

            print(" ".join(row))

        print("\n=====================================")

