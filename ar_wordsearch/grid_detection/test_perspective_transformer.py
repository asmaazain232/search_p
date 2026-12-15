
import cv2
import numpy as np

from grid_detection.perspective_transformer import (
    warp_candidate,
    perspective_transform
)

# Create a test image
image = np.full((500, 500, 3), 255, dtype=np.uint8)

# Draw a rectangular grid-like shape
cv2.rectangle(
    image,
    (100, 100),
    (400, 400),
    (0, 0, 0),
    4
)

# Define four corners
polygon = np.array([
    [[100, 100]],
    [[400, 100]],
    [[400, 400]],
    [[100, 400]]
], dtype=np.float32)

# Test temporary candidate warp
warped_candidate = warp_candidate(image, polygon)

print("Candidate warp shape:", warped_candidate.shape)

# Test final perspective transformation
refined_corners = polygon.reshape(4, 2)

warped_grid, H_original, H_inverse = perspective_transform(
    image,
    refined_corners
)

print("Final warp shape:", warped_grid.shape)

# Validate homography matrices
identity_check = H_original @ H_inverse

print("\nH * H_inverse:")
print(identity_check)

print(
    "\nInverse Error:",
    np.max(np.abs(identity_check - np.eye(3)))
)

assert warped_candidate.shape == (600, 600, 3)
assert warped_grid.shape == (700, 700, 3)
assert np.allclose(identity_check, np.eye(3), atol=1e-5)

print("\nPerspective Transformer Test Passed!")
