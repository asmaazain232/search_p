import csv
from pathlib import Path
from collections import Counter

from letter_recognition.similar_letters import (
    are_confusable,
    get_confusable_group,
    build_feature_profiles
)
from letter_recognition.confusion_matrix import (
    CANDIDATES_PATH,
    GROUND_TRUTH_PATH,
    EVALUATION_DIR,
    load_ground_truth
)


# ==========================================
# 1. Paths
# ==========================================

REPORT_PATH = EVALUATION_DIR / "error_analysis.txt"

REQUIRED_ERROR_COUNT = 5


# ==========================================
# 2. Load Candidates
# ==========================================

def load_candidates(csv_path=CANDIDATES_PATH):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Candidates file not found: {csv_path}"
        )

    cells = {}

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for item in reader:

            key = (
                int(item["row"]),
                int(item["column"])
            )

            if key not in cells:
                cells[key] = {
                    "row": key[0],
                    "column": key[1],
                    "candidates": []
                }

            cells[key]["candidates"].append({
                "rank": int(item["rank"]),
                "letter": item["letter"].strip().upper(),
                "similarity": float(item["similarity"]),
                "confidence": float(item["confidence"]),
                "font": item.get("font", "")
            })

    for cell in cells.values():
        cell["candidates"] = sorted(
            cell["candidates"],
            key=lambda candidate: candidate["rank"]
        )

    if not cells:
        raise ValueError("No candidates found!")

    return cells


# ==========================================
# 3. Analyze Errors
# ==========================================

def analyze_errors(candidates, ground_truth):

    missing_cells = set(ground_truth) - set(candidates)

    if missing_cells:
        raise ValueError(
            f"Missing predictions for cells: {sorted(missing_cells)}"
        )

    errors = []

    for key in sorted(ground_truth):

        actual = ground_truth[key]
        cell_candidates = candidates[key]["candidates"]

        if not cell_candidates:
            raise ValueError(f"No candidates for cell {key}")

        predicted = cell_candidates[0]["letter"]
        top_confidence = cell_candidates[0]["confidence"]

        if predicted == actual:
            continue

        actual_rank = None
        actual_similarity = None
        actual_confidence = None

        for candidate in cell_candidates:

            if candidate["letter"] == actual:
                actual_rank = candidate["rank"]
                actual_similarity = candidate["similarity"]
                actual_confidence = candidate["confidence"]
                break

        errors.append({
            "row": key[0],
            "column": key[1],
            "actual": actual,
            "predicted": predicted,
            "top_confidence": top_confidence,
            "actual_rank": actual_rank,
            "actual_similarity": actual_similarity,
            "actual_confidence": actual_confidence,
            "in_top_k": actual_rank is not None,
            "confusable": are_confusable(actual, predicted),
            "group": get_confusable_group(predicted)
        })

    return errors


# ==========================================
# 5. Summarize Pairs
# ==========================================

def summarize_pairs(errors):

    counter = Counter(
        (error["actual"], error["predicted"])
        for error in errors
    )

    return [
        {"actual": actual, "predicted": predicted, "count": count}
        for (actual, predicted), count in counter.most_common()
    ]


# ==========================================
# 6. Build Report
# ==========================================

def build_report(total_cells, errors, profiles):

    lines = []

    lines.append("LETTER RECOGNITION ERROR ANALYSIS")
    lines.append("=" * 40)
    lines.append("")
    lines.append(f"Total cells: {total_cells}")
    lines.append(f"Errors: {len(errors)}")
    lines.append(
        f"Accuracy: {(total_cells - len(errors)) / total_cells * 100:.2f}%"
    )
    lines.append("")

    lines.append("ERRORS")
    lines.append("-" * 40)

    if not errors:
        lines.append("No errors found.")
    else:
        for index, error in enumerate(errors, start=1):

            rank_text = (
                f"rank {error['actual_rank']}"
                if error["in_top_k"]
                else "not in top candidates"
            )

            lines.append(
                f"{index}. Cell ({error['row']}, {error['column']}): "
                f"actual {error['actual']}, "
                f"predicted {error['predicted']} | "
                f"top confidence {error['top_confidence']:.3f} | "
                f"actual {rank_text} | "
                f"confusable: {'yes' if error['confusable'] else 'no'}"
            )

            if error["confusable"]:
                lines.append(
                    "   group: " + ", ".join(error["group"])
                )

    lines.append("")

    lines.append("CONFUSED PAIRS")
    lines.append("-" * 40)

    pairs = summarize_pairs(errors)

    if not pairs:
        lines.append("No confused pairs.")
    else:
        for pair in pairs:
            lines.append(
                f"Actual {pair['actual']} -> "
                f"Predicted {pair['predicted']}: "
                f"{pair['count']} times"
            )

    lines.append("")

    lines.append("FEATURE PROFILES FOR CONFUSABLE LETTERS")
    lines.append("-" * 40)

    letters = sorted({
        letter
        for error in errors
        for letter in (error["actual"], error["predicted"])
        if len(error["group"]) > 1 or error["confusable"]
    })

    if not letters:
        lines.append("No confusable letters in the errors.")
    else:
        lines.append("Letter | Holes (avg) | Aspect Ratio (avg)")
        for letter in letters:
            profile = profiles[letter]
            lines.append(
                f"{letter} | {profile['holes']:.2f} | "
                f"{profile['aspect_ratio']:.3f}"
            )

    lines.append("")

    if len(errors) < REQUIRED_ERROR_COUNT:
        lines.append("NOTE")
        lines.append("-" * 40)
        lines.append(
            f"The task asks to analyze at least {REQUIRED_ERROR_COUNT} errors. "
            f"The current data has {len(errors)} error(s). "
            "More test cells or snapshots are needed."
        )
        lines.append("")

    return "\n".join(lines)


# ==========================================
# 7. Evaluate
# ==========================================

def evaluate(
    candidates_path=CANDIDATES_PATH,
    ground_truth_path=GROUND_TRUTH_PATH,
    report_path=REPORT_PATH
):

    candidates = load_candidates(candidates_path)
    ground_truth = load_ground_truth(Path(ground_truth_path))
    profiles = build_feature_profiles()

    errors = analyze_errors(candidates, ground_truth)

    report = build_report(
        total_cells=len(ground_truth),
        errors=errors,
        profiles=profiles
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report + "\n")

    return {
        "total_cells": len(ground_truth),
        "errors": errors,
        "pairs": summarize_pairs(errors),
        "report": report,
        "report_path": report_path
    }


# ==========================================
# 8. Main
# ==========================================

if __name__ == "__main__":

    result = evaluate()

    print(result["report"])

    print("\nReport saved:", result["report_path"])
