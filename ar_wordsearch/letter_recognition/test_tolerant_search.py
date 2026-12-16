from letter_recognition.search_engine import SearchEngine
from letter_recognition.tolerant_search import TolerantSearch


# ==========================================
# 1. Build Synthetic Grid And Candidates
# ==========================================

grid = [
    ["C", "A", "T", "S"],
    ["D", "O", "G", "X"],
    ["B", "I", "R", "D"],
    ["M", "O", "O", "N"]
]


def make_cell(letter, confidence, candidates):
    return {
        "letter": letter,
        "confidence": confidence,
        "candidates": [
            {
                "letter": candidate_letter,
                "score": score,
                "confidence": score,
                "font": "simplex"
            }
            for candidate_letter, score in candidates
        ]
    }


# Cell (0, 1) is uncertain: A (0.45) with O as second candidate
candidates = [[None] * 4 for _ in range(4)]

for row in range(4):
    for col in range(4):
        letter = grid[row][col]
        candidates[row][col] = make_cell(
            letter,
            0.95,
            [(letter, 0.95)]
        )

candidates[0][1] = make_cell(
    "A",
    0.45,
    [("A", 0.45), ("O", 0.40), ("Q", 0.30)]
)


engine = SearchEngine()
tolerant = TolerantSearch(engine)


# ==========================================
# 2. Exact Word
# ==========================================

results = engine.search(grid, ["BIRD"], candidates=candidates)

assert results[0]["found"] is True
assert results[0]["doubtful"] is False
assert results[0]["direction"] == "right"
assert results[0]["start"] == (2, 0)

print("Exact word BIRD: OK")


# ==========================================
# 3. Tolerant Word
# ==========================================

results = engine.search(grid, ["COT"], candidates=candidates)
result = results[0]

assert result["found"] is True
assert result["doubtful"] is True
assert result["cells"] == [(0, 0), (0, 1), (0, 2)]
assert len(result["substitutions"]) == 1

substitution = result["substitutions"][0]

assert substitution["row"] == 0
assert substitution["col"] == 1
assert substitution["actual"] == "A"
assert substitution["replaced_with"] == "O"

print("Tolerant word COT: OK")


# ==========================================
# 4. Wrong Letter Not In Candidates
# ==========================================

results = engine.search(grid, ["CXT"], candidates=candidates)

assert results[0]["found"] is False

print("Unknown replacement CXT rejected: OK")


# ==========================================
# 5. High Confidence Cell Is Not Replaced
# ==========================================

high_confidence = [[None] * 4 for _ in range(4)]

for row in range(4):
    for col in range(4):
        letter = grid[row][col]
        high_confidence[row][col] = make_cell(
            letter,
            0.95,
            [(letter, 0.95)]
        )

high_confidence[0][1] = make_cell(
    "A",
    0.90,
    [("A", 0.90), ("O", 0.85)]
)

results = engine.search(grid, ["COT"], candidates=high_confidence)

assert results[0]["found"] is False

print("High confidence cell not replaced: OK")


# ==========================================
# 6. Word With No Candidates Stays Exact Only
# ==========================================

result = engine.search_word(grid, "COT")

assert result["found"] is False

print("No candidates, exact only: OK")


# ==========================================
# 7. Summary
# ==========================================

print("\n==================================")
print("Tolerant Search Test Passed!")
print("==================================")
