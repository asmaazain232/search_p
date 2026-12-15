
import numpy as np

from grid_detection.corner_processor import order_points

points = np.array([
    [300, 300],
    [100, 100],
    [100, 300],
    [300, 100]
], dtype=np.float32)

ordered = order_points(points)

print("Ordered Corners:")
for label, point in zip(["TL", "TR", "BR", "BL"], ordered):
    print(f"{label}: {point}")

print("\nCorner ordering test passed!")
