from pathlib import Path

import cv2

from grid_detection.grid_detector import GridDetector
from letter_recognition.grid_reader import GridReader
from letter_recognition.search_engine import SearchEngine, load_words
from letter_recognition.orientation_detector import OrientationResolver


# ==========================================
# 1. Load Image And Words
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    BASE_DIR
    / "snapshots"
    / "snapshot_20261214_152519_850417 copy.jpg"
)

WORDS_PATH = (
    BASE_DIR.parent
    / "data"
    / "words"
    / "word.txt"
)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")

words = load_words(WORDS_PATH)

print("Words:", words)


# ==========================================
# 2. Detect Grid
# ==========================================

detector = GridDetector()
detection = detector.detect(image, save_homography=False)

if not detection["success"]:
    raise SystemExit(f"Grid detection failed: {detection['message']}")

warped_grid = detection["warped_grid"]
rows = detection["rows"]
columns = detection["columns"]

print("Grid size:", rows, "x", columns)


# ==========================================
# 3. Resolve Orientation
# ==========================================

reader = GridReader()
engine = SearchEngine()

resolver = OrientationResolver(reader, engine)

result = resolver.resolve(
    warped_grid,
    rows,
    columns,
    words
)

print("Best rotation:", result["angle"], "degrees")
print("Exact words found:", result["exact_found"])
print("Doubtful words found:", result["doubtful_found"])

print("\nRecognized letters:")

for row in result["letters"]:
    print(" ".join(row))

print("\nSearch results:")

for item in result["results"]:
    print(
        f"{item['word']}: found={item['found']} "
        f"doubtful={item['doubtful']} "
        f"start={item['start']} "
        f"direction={item['direction']}"
    )

assert result["rotation"] in (0, 1, 2, 3)
assert len(result["trials"]) == 4
assert len(result["letters"]) == rows
assert len(result["letters"][0]) == columns
assert result["exact_found"] + result["doubtful_found"] > 0

print("\n==================================")
print("Orientation Detector Test Passed!")
print("==================================")
