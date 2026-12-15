
import numpy as np

from grid_detection.dimension_detector import projection_regularity

# Create a synthetic binary grid
binary = np.zeros((700, 700), dtype=np.uint8)

# Draw 10 horizontal and 10 vertical lines
for i in range(10):
    position = 50 + i * 65

    binary[position:position + 3, :] = 255
    binary[:, position:position + 3] = 255

score, horizontal_peaks, vertical_peaks = projection_regularity(binary)

print("Horizontal Peaks:", horizontal_peaks)
print("Vertical Peaks:", vertical_peaks)

print("Detected Horizontal Peaks:", len(horizontal_peaks))
print("Detected Vertical Peaks:", len(vertical_peaks))

print("Regularity Score:", score)

assert len(horizontal_peaks) >= 6
assert len(vertical_peaks) >= 6
assert 0 <= score <= 1

print("\nDimension Detector Test Passed!")
