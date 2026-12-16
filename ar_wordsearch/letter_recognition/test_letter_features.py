
import cv2
import csv
from pathlib import Path

from letter_recognition.letter_features import (
    extract_features,
    print_features
)


# ==========================================
# 1. Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CELLS_DIR = BASE_DIR / "results" / "cells"

OUTPUT_DIR = BASE_DIR / "results" / "features"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. Load Extracted Cells
# ==========================================

cell_files = sorted(
    CELLS_DIR.glob("cell_r*_c*.png")
)

if not cell_files:
    raise FileNotFoundError(
        f"No cells found in {CELLS_DIR}"
    )

print("Found cells:", len(cell_files))


# ==========================================
# 3. Extract Features
# ==========================================

results = []

for cell_path in cell_files:

    image = cv2.imread(
        str(cell_path)
    )

    if image is None:
        print("Could not read:", cell_path.name)
        continue

    features = extract_features(image)

    results.append({
        "cell": cell_path.name,
        **features
    })


# ==========================================
# 4. Display First 10 Results
# ==========================================

print("\n========== Feature Results ==========")

for item in results[:10]:

    print("\nCell:", item["cell"])

    print_features({
        "holes": item["holes"],
        "aspect_ratio": item["aspect_ratio"],
        "components": item["components"]
    })


# ==========================================
# 5. Save CSV
# ==========================================

csv_path = OUTPUT_DIR / "cell_features.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "cell",
            "holes",
            "aspect_ratio",
            "components"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# 6. Validate
# ==========================================

assert len(results) == len(cell_files)

for item in results:

    assert item["holes"] >= 0
    assert item["components"] >= 0
    assert item["aspect_ratio"] >= 0

print("\n================================")
print("Letter Features Test Passed!")
print("================================")

print("Processed cells:", len(results))
print("Saved results:", csv_path)
