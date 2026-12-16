
import cv2
import csv
import numpy as np
from pathlib import Path

from letter_recognition.letter_reader import LetterReader


# ==========================================
# 1. Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CELLS_DIR = BASE_DIR / "results" / "cells"

OUTPUT_DIR = BASE_DIR / "results" / "letter_reading"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. Initialize Reader
# ==========================================

reader = LetterReader()

cell_files = sorted(
    CELLS_DIR.glob("cell_r*_c*.png")
)

if not cell_files:
    raise FileNotFoundError(
        f"No extracted cells found in: {CELLS_DIR}"
    )

print("Found cells:", len(cell_files))


# ==========================================
# 3. Recognize All Cells
# ==========================================

all_results = []

for cell_path in cell_files:

    cell_image = cv2.imread(
        str(cell_path)
    )

    if cell_image is None:
        print("Could not read:", cell_path.name)
        continue

    candidates = reader.recognize_cell(
        cell_image,
        top_k=3
    )

    # Extract row and column from filename
    name_parts = cell_path.stem.split("_")

    row = int(name_parts[1][1:])
    col = int(name_parts[2][1:])

    for rank, candidate in enumerate(
        candidates,
        start=1
    ):

        all_results.append({
            "cell": cell_path.name,
            "row": row,
            "column": col,
            "rank": rank,
            "letter": candidate["letter"],
            "similarity": candidate["score"],
            "confidence": candidate["confidence"],
            "font": candidate["font"]
        })

    # Print first 10 cells
    if len(all_results) <= 30:

        print(
            f"\nCell ({row}, {col})"
        )

        reader.print_results(candidates)


# ==========================================
# 4. Validate Results
# ==========================================

processed_cells = len({
    item["cell"] for item in all_results
})

assert processed_cells == len(cell_files), (
    "Some cells were not processed!"
)

for item in all_results:

    assert np.isfinite(item["similarity"])

    assert 0.0 <= item["confidence"] <= 1.0

print("\nAll cells processed successfully!")


# ==========================================
# 5. Save CSV Results
# ==========================================

csv_path = OUTPUT_DIR / "letter_candidates.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "cell",
        "row",
        "column",
        "rank",
        "letter",
        "similarity",
        "confidence",
        "font"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# ==========================================
# 6. Save Recognized Grid
# ==========================================

recognized_grid = []

for row in range(10):

    row_letters = []

    for col in range(10):

        cell_name = f"cell_r{row}_c{col}.png"

        cell_results = [
            item for item in all_results
            if item["cell"] == cell_name
            and item["rank"] == 1
        ]

        if cell_results:
            row_letters.append(
                cell_results[0]["letter"]
            )
        else:
            row_letters.append("?")

    recognized_grid.append(row_letters)


grid_path = OUTPUT_DIR / "recognized_grid.txt"

with open(
    grid_path,
    "w",
    encoding="utf-8"
) as file:

    for row in recognized_grid:

        line = " ".join(row)

        file.write(line + "\n")

        print(line)


# ==========================================
# 7. Final Summary
# ==========================================

print("\n================================")
print("Letter Reader Test Passed!")
print("================================")

print("Processed cells:", processed_cells)
print("Candidates per cell: 3")
print("Total candidate records:", len(all_results))

print("\nCSV saved:", csv_path)
print("Recognized grid saved:", grid_path)
