
import cv2
import numpy as np


def calculate_iou(poly1, poly2):
    """
    Calculate Intersection over Union between two polygons.
    """

    poly1 = poly1.astype(np.float32)
    poly2 = poly2.astype(np.float32)

    area1 = cv2.contourArea(poly1)
    area2 = cv2.contourArea(poly2)

    intersection_area, _ = cv2.intersectConvexConvex(
        poly1,
        poly2
    )

    union_area = area1 + area2 - intersection_area

    if union_area == 0:
        return 0

    return intersection_area / union_area


def remove_duplicate_candidates(candidates, iou_threshold=0.90):
    """
    Remove overlapping duplicate candidates using NMS.

    Each candidate has the structure:
    (score, area, polygon, warped, binary)
    """

    # Sort by regularity score (highest first)
    candidates = sorted(
        candidates,
        key=lambda item: item[0],
        reverse=True
    )

    selected = []

    while candidates:

        # Keep the candidate with highest score
        best = candidates.pop(0)
        selected.append(best)

        remaining = []

        for candidate in candidates:

            iou = calculate_iou(
                best[2],
                candidate[2]
            )

            # Keep only candidates that are not duplicates
            if iou < iou_threshold:
                remaining.append(candidate)

        candidates = remaining

    return selected



def validate_grid_candidates(
    candidates,
    projection_function,
    min_grid_score=0.85,
    min_rows=6,
    min_columns=6
):
    """
    Validate candidates using:
    1. Minimum regularity score.
    2. Minimum number of horizontal peaks.
    3. Minimum number of vertical peaks.
    """

    valid_candidates = []

    for item in candidates:

        score, area, polygon, warped, binary = item

        _, h_peaks, v_peaks = projection_function(binary)

        if (
            score >= min_grid_score
            and len(h_peaks) >= min_rows
            and len(v_peaks) >= min_columns
        ):
            valid_candidates.append(item)

    return valid_candidates
