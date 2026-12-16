from pathlib import Path

from letter_recognition.search_engine import (
    SearchEngine,
    load_words
)


# ==========================================
# 1. Load Words From File
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

WORDS_PATH = BASE_DIR / "data" / "words" / "word.txt"

words = load_words(WORDS_PATH)

print("Loaded words:", words)

assert words == [
    "CAMERA",
    "FILTER",
    "MATRIX",
    "PIXEL",
    "CORNER",
    "EDGE",
    "KERNEL",
    "VISION",
    "ROBOT"
]


# ==========================================
# 2. Synthetic Grid
# ==========================================

grid = [
    "PYTHON",
    "ACBDEF",
    "AREMAC",
    "GAIJKL",
    "SINOIT",
    "LEVELZ"
]

engine = SearchEngine()


# ==========================================
# 3. Horizontal Word
# ==========================================

result = engine.search_word(grid, "PYTHON")

assert result["found"] is True
assert result["doubtful"] is False
assert result["start"] == (0, 0)
assert result["direction"] == "right"
assert result["cells"] == [
    (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)
]

print("PYTHON found:", result["start"], result["direction"])


# ==========================================
# 4. Reversed Horizontal Word
# ==========================================

result = engine.search_word(grid, "CAMERA")

assert result["found"] is True
assert result["start"] == (2, 5)
assert result["direction"] == "left"
assert result["cells"] == [
    (2, 5), (2, 4), (2, 3), (2, 2), (2, 1), (2, 0)
]

print("CAMERA found:", result["start"], result["direction"])


# ==========================================
# 5. Diagonal Word
# ==========================================

diagonal_grid = [
    "HZZ",
    "ZEZ",
    "ZZX"
]

result = engine.search_word(diagonal_grid, "HEX")

assert result["found"] is True
assert result["start"] == (0, 0)
assert result["direction"] == "down_right"
assert result["cells"] == [(0, 0), (1, 1), (2, 2)]

print("HEX found:", result["start"], result["direction"])


# ==========================================
# 6. Palindrome Word
# ==========================================

result = engine.search_word(grid, "LEVEL")

assert result["found"] is True
assert result["start"] == (5, 0)
assert result["direction"] == "right"

print("LEVEL found:", result["start"], result["direction"])


# ==========================================
# 7. Missing Word
# ==========================================

result = engine.search_word(grid, "VISION")

assert result["found"] is False
assert result["doubtful"] is False
assert result["cells"] == []
assert result["start"] is None

print("VISION missing: OK")


# ==========================================
# 8. Repeated Words
# ==========================================

results = engine.search(grid, ["PYTHON", "PYTHON", "VISION"])

assert len(results) == 3
assert results[0]["found"] is True
assert results[1]["found"] is True
assert results[2]["found"] is False

print("Repeated words: OK")


# ==========================================
# 9. Summary
# ==========================================

summary = engine.summarize(results)

assert summary["exact"] == ["PYTHON", "PYTHON"]
assert summary["missing"] == ["VISION"]

print("\n==================================")
print("Search Engine Test Passed!")
print("==================================")
