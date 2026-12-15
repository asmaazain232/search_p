
import cv2
import numpy as np

from grid_detection.candidate_validator import (
    calculate_iou,
    remove_duplicate_candidates
)

# Create two overlapping rectangles
poly1 = np.array([
    [[100, 100]],
    [[300, 100]],
    [[300, 300]],
    [[100, 300]]
], dtype=np.float32)

poly2 = np.array([
    [[110, 110]],
    [[310, 110]],
    [[310, 310]],
    [[110, 310]]
], dtype=np.float32)

# Test IoU
iou = calculate_iou(poly1, poly2)

print("IoU:", iou)

assert 0 <= iou <= 1

# Create candidate records
dummy_image = np.zeros((600, 600), dtype=np.uint8)

candidates = [
    (0.90, 40000, poly1, dummy_image, dummy_image),
    (0.85, 40000, poly2, dummy_image, dummy_image)
]

selected = remove_duplicate_candidates(
    candidates,
    iou_threshold=0.80
)

print("Candidates before NMS:", len(candidates))
print("Candidates after NMS:", len(selected))

assert len(selected) == 1
assert selected[0][0] == 0.90

print("\nCandidate Validator Test Passed!")
