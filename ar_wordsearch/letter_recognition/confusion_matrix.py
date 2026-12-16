
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CANDIDATES_PATH = (
    BASE_DIR
    / "results"
    / "letter_reading"
    / "letter_candidates.csv"
)

EVALUATION_DIR = (
    BASE_DIR
    / "results"
    / "evaluation"
)

GROUND_TRUTH_PATH = (
    EVALUATION_DIR
    / "ground_truth.csv"
)

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. Load Top Predictions
# ==========================================

def load_predictions(csv_path):

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Candidates file not found: {csv_path}"
        )

    predictions = {}

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for item in reader:

            if int(item["rank"]) != 1:
                continue

            key = (
                int(item["row"]),
                int(item["column"])
            )

            predictions[key] = item["letter"].strip().upper()

    if not predictions:
        raise ValueError("No top predictions found!")

    return predictions


# ==========================================
# 3. Create Ground Truth Template
# ==========================================

def create_ground_truth_template(
    predictions,
    output_path
):

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "row",
                "column",
                "true_letter"
            ]
        )

        writer.writeheader()

        for row, column in sorted(predictions):

            writer.writerow({
                "row": row,
                "column": column,
                "true_letter": ""
            })

    print("\nGround truth template created!")
    print("File:", output_path)


# ==========================================
# 4. Load Ground Truth
# ==========================================

def load_ground_truth(csv_path):

    ground_truth = {}

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for item in reader:

            row = int(item["row"])
            column = int(item["column"])

            letter = item["true_letter"].strip().upper()

            if not letter:
                raise ValueError(
                    f"Missing true letter at cell ({row}, {column})"
                )

            if len(letter) != 1 or not letter.isalpha():
                raise ValueError(
                    f"Invalid letter at cell ({row}, {column}): {letter}"
                )

            ground_truth[(row, column)] = letter

    return ground_truth


# ==========================================
# 5. Build Confusion Matrix
# ==========================================

def build_confusion_matrix(
    ground_truth,
    predictions
):

    if set(ground_truth) != set(predictions):

        missing_predictions = (
            set(ground_truth) - set(predictions)
        )

        missing_labels = (
            set(predictions) - set(ground_truth)
        )

        raise ValueError(
            "Cell mismatch!\n"
            f"Missing predictions: {missing_predictions}\n"
            f"Missing ground truth: {missing_labels}"
        )

    labels = sorted(
        set(ground_truth.values()) |
        set(predictions.values())
    )

    label_indices = {
        letter: index
        for index, letter in enumerate(labels)
    }

    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=int
    )

    for cell in ground_truth:

        actual = ground_truth[cell]
        predicted = predictions[cell]

        matrix[
            label_indices[actual],
            label_indices[predicted]
        ] += 1

    return labels, matrix


# ==========================================
# 6. Calculate Evaluation Metrics
# ==========================================

def calculate_metrics(labels, matrix):

    total = np.sum(matrix)
    correct = np.trace(matrix)

    accuracy = correct / total if total else 0

    metrics = []

    for index, letter in enumerate(labels):

        true_positive = matrix[index, index]

        false_positive = (
            np.sum(matrix[:, index]) - true_positive
        )

        false_negative = (
            np.sum(matrix[index, :]) - true_positive
        )

        precision = (
            true_positive /
            (true_positive + false_positive)
            if true_positive + false_positive else 0
        )

        recall = (
            true_positive /
            (true_positive + false_negative)
            if true_positive + false_negative else 0
        )

        f1 = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall else 0
        )

        support = np.sum(matrix[index, :])

        metrics.append({
            "letter": letter,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support)
        })

    return accuracy, metrics


# ==========================================
# 7. Find Most Confused Pairs
# ==========================================

def find_confused_pairs(labels, matrix):

    pairs = []

    for i, actual in enumerate(labels):

        for j, predicted in enumerate(labels):

            if i != j and matrix[i, j] > 0:

                pairs.append({
                    "actual": actual,
                    "predicted": predicted,
                    "count": int(matrix[i, j])
                })

    return sorted(
        pairs,
        key=lambda item: item["count"],
        reverse=True
    )


# ==========================================
# 8. Save Confusion Matrix Image
# ==========================================

def save_confusion_matrix(labels, matrix, output_path):

    fig, ax = plt.subplots(
        figsize=(max(8, len(labels) * 0.6),
                 max(7, len(labels) * 0.5))
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted Letter")
    ax.set_ylabel("Actual Letter")

    ax.set_title("Letter Recognition Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150
    )

    plt.close(fig)


# ==========================================
# 9. Save Evaluation Report
# ==========================================

def save_report(
    output_path,
    accuracy,
    metrics,
    confused_pairs,
    total
):

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("LETTER RECOGNITION EVALUATION\n")
        file.write("=" * 40 + "\n\n")

        file.write(f"Total cells: {total}\n")
        file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

        file.write("PER LETTER METRICS\n")
        file.write("-" * 40 + "\n")

        for item in metrics:

            file.write(
                f"{item['letter']} | "
                f"Precision: {item['precision']:.3f} | "
                f"Recall: {item['recall']:.3f} | "
                f"F1: {item['f1']:.3f} | "
                f"Support: {item['support']}\n"
            )

        file.write("\nMOST CONFUSED PAIRS\n")
        file.write("-" * 40 + "\n")

        for pair in confused_pairs:

            file.write(
                f"Actual {pair['actual']} -> "
                f"Predicted {pair['predicted']}: "
                f"{pair['count']} times\n"
            )


# ==========================================
# 10. Main
# ==========================================

def main():

    print("Loading predictions...")

    predictions = load_predictions(
        CANDIDATES_PATH
    )

    print("Found predicted cells:", len(predictions))

    # Create template if it does not exist
    if not GROUND_TRUTH_PATH.exists():

        create_ground_truth_template(
            predictions,
            GROUND_TRUTH_PATH
        )

        print("\nFill in true_letter for every cell.")
        print("Then run this test again.")

        return

    ground_truth = load_ground_truth(
        GROUND_TRUTH_PATH
    )

    print(
        "Loaded ground truth cells:",
        len(ground_truth)
    )

    # Build matrix
    labels, matrix = build_confusion_matrix(
        ground_truth,
        predictions
    )

    # Calculate metrics
    accuracy, metrics = calculate_metrics(
        labels,
        matrix
    )

    confused_pairs = find_confused_pairs(
        labels,
        matrix
    )

    # Save outputs
    matrix_path = (
        EVALUATION_DIR
        / "confusion_matrix.png"
    )

    report_path = (
        EVALUATION_DIR
        / "evaluation_report.txt"
    )

    save_confusion_matrix(
        labels,
        matrix,
        matrix_path
    )

    save_report(
        report_path,
        accuracy,
        metrics,
        confused_pairs,
        len(predictions)
    )

    # Print results
    print("\n========== Evaluation Results ==========")

    print("Total cells:", len(predictions))

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    print("\nConfusion Matrix:")
    print("Labels:", labels)
    print(matrix)

    print("\nMost Confused Pairs:")

    for pair in confused_pairs[:10]:

        print(
            f"Actual {pair['actual']} -> "
            f"Predicted {pair['predicted']}: "
            f"{pair['count']}"
        )

    print("\nEvaluation completed successfully!")

    print("Matrix saved:", matrix_path)
    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
