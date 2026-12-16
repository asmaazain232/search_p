
import cv2
from pathlib import Path

from grid_detection.grid_detector import GridDetector
from letter_recognition.cell_extractor import extract_cells


# =====================================
# 1. Load Original Image
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    BASE_DIR
    / "snapshots"
    / "snapshot_20261214_150851_218899.jpg"
)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

print("Original image:", image.shape)


# =====================================
# 2. Detect Grid
# =====================================

detector = GridDetector()

result = detector.detect(image)

if not result["success"]:
    print("Grid detection failed!")
    print(result["message"])
    raise SystemExit


warped_grid = result["warped_grid"]

rows = result["rows"]
columns = result["columns"]

print("Detected rows:", rows)
print("Detected columns:", columns)


# =====================================
# 3. Extract Cells
# =====================================

cells = extract_cells(
    warped_grid,
    rows,
    columns,
    margin_ratio=0.12
)

print("\nTotal extracted cells:", len(cells))

assert len(cells) == rows * columns


# =====================================
# 4. Save Extracted Cells
# =====================================

OUTPUT_DIR = (
    BASE_DIR
    / "letter_recognition"
    / "results"
    / "cells"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for cell in cells:

    row = cell["row"]
    col = cell["col"]

    filename = f"cell_r{row}_c{col}.png"

    cv2.imwrite(
        str(OUTPUT_DIR / filename),
        cell["image"]
    )


# =====================================
# 5. Display Sample Cells
# =====================================

print("\nFirst 5 extracted cells:")

for cell in cells[:5]:

    print(
        f"Row: {cell['row']} | "
        f"Column: {cell['col']} | "
        f"Shape: {cell['image'].shape}"
    )

    cv2.imshow(
        f"Cell ({cell['row']}, {cell['col']})",
        cv2.resize(
            cell["image"],
            (150, 150)
        )
    )

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nCell Extraction Test Passed!")
print("Results saved in:", OUTPUT_DIR)
