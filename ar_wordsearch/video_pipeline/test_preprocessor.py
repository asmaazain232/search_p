
import cv2
from video_pipeline import FramePreprocessor
from pathlib import Path

# Load the latest snapshot
# Load a specific snapshot
image_path = (
    Path(__file__).resolve().parent.parent.parent
    / "snapshot"
    / "snapshot_20261214_142156_532218.jpg"
)

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

print("Selected image:", image_path)

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Could not load snapshot!")
if image is None:
    raise ValueError("Could not load snapshot!")


# Initialize preprocessor
preprocessor = FramePreprocessor(max_width=800)

# Process image
results = preprocessor.process(image)

# Display dimensions and information
print("========== Preprocessing Test ==========")

for name, frame in results.items():
    print(f"{name}:")
    print(f"  Shape: {frame.shape}")
    print(f"  Data type: {frame.dtype}")

# Verify output
assert results["original"].shape == image.shape
assert len(results["processed"].shape) == 2
assert len(results["detection_gray"].shape) == 2
assert results["detection_gray"].shape[1] <= 800

print("\nAll preprocessing checks passed!")

# Display results
# Display images without changing processing results
def resize_for_display(image, max_width=420, max_height=550):
    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


original_display = resize_for_display(results["original"])
processed_display = resize_for_display(results["processed"])
detection_display = resize_for_display(results["detection_gray"])

cv2.imshow("Original", original_display)
cv2.imshow("Processed", processed_display)
cv2.imshow("Detection Gray", detection_display)

cv2.waitKey(0)
cv2.destroyAllWindows()
