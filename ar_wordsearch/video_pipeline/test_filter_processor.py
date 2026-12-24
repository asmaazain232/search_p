# python -m video_pipeline.test_filter_processor 
import cv2
from pathlib import Path
from video_pipeline import FilterProcessor

# Load latest snapshot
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


# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Initialize FilterProcessor
filter_processor = FilterProcessor()

# Apply all filters
results = filter_processor.process_all(gray)

print("\n========== Filter Processor Test ==========")

# Display information and verify outputs
for name, frame in results.items():
    print(f"\n{name}:")
    print("Shape:", frame.shape)
    print("Data type:", frame.dtype)

    assert frame.shape == gray.shape, (
        f"{name} changed the image dimensions!"
    )

    assert frame.dtype == gray.dtype, (
        f"{name} changed the image data type!"
    )

    assert frame is not None

print("\nAll filter outputs passed the checks!")

# Resize images for display only
def resize_for_display(image, max_width=420, max_height=550):
    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA
    )

# Display results
for name, frame in results.items():
    display_image = resize_for_display(frame)
    cv2.imshow(name, display_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
