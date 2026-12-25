
import cv2
from pathlib import Path

from grid_detection.grid_detector import GridDetector

def resize_for_display(image, max_width=900, max_height=650):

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
# Image path
image_path = str(
    Path(__file__).resolve().parent.parent.parent
    / "snapshot"
    / "snapshot_20261214_142156_532218.jpg"
)

# Load image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {image_path}"
    )

print("Original image shape:", image.shape)


# Initialize detector
detector = GridDetector()

# Detect grid
result = detector.detect(image)


# Display results
if not result["success"]:

    print("\nGrid Detection Failed!")
    print("Reason:", result["message"])

else:

    print("\nGrid Detection Successful!")

    print("Candidate count:", result["candidates_count"])
    print("Valid candidates:", result["valid_candidates_count"])

    print("Grid score:", result["score"])
    print("Final score:", result["final_score"])

    print("Rows:", result["rows"])
    print("Columns:", result["columns"])

    print("Number of cells:", len(result["cell_map"]))

    print("\nHomography Matrix:")
    print(result["H_original"])

    print("\nInverse Homography Matrix:")
    print(result["H_inverse"])

    # Display detected grid
    cv2.imshow(
    "Original Image",
    resize_for_display(image)
    )

    cv2.imshow(
        "Detected Grid",
        resize_for_display(result["warped_grid"])
    )

    cv2.imshow(
        "Binary Grid",
        resize_for_display(result["binary"])
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
