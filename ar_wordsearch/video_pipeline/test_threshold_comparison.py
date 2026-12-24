
import cv2
import numpy as np
import time
from pathlib import Path


# =====================================
# 1. SETTINGS
# =====================================

IMAGE_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "snapshot"
    / "snapshot_20261214_142156_532218.jpg"
)

OUTPUT_DIR = Path("threshold_comparison_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPEATS = 10

# Adaptive Threshold settings
BLOCK_SIZE = 31
C_VALUE = 10


# =====================================
# 2. LOAD IMAGE
# =====================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Image loaded successfully!")
print("Image shape:", gray.shape)


# =====================================
# 3. UNEVEN ILLUMINATION
# =====================================

def add_uneven_illumination(image):

    height, width = image.shape

    x = np.linspace(0.55, 1.25, width)
    illumination = np.tile(x, (height, 1))

    result = image.astype(np.float32) * illumination

    return np.clip(result, 0, 255).astype(np.uint8)


uneven_image = add_uneven_illumination(gray)


# =====================================
# 4. THRESHOLD METHODS
# =====================================

def apply_otsu(image):

    _, result = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return result


def apply_adaptive(image):

    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        BLOCK_SIZE,
        C_VALUE
    )


methods = {
    "Otsu": apply_otsu,
    "Adaptive": apply_adaptive
}


# =====================================
# 5. MEASURE EXECUTION TIME
# =====================================

def measure_time(function, image):

    function(image)  # Warm-up

    start = time.perf_counter()

    for _ in range(REPEATS):
        result = function(image)

    end = time.perf_counter()

    average_time = (
        (end - start) / REPEATS
    ) * 1000

    return result, average_time


# =====================================
# 6. RUN EXPERIMENT
# =====================================

test_images = {
    "Original": gray,
    "Uneven": uneven_image
}

results = {}

for image_name, input_image in test_images.items():

    results[image_name] = {}

    for method_name, method_function in methods.items():

        output, elapsed_time = measure_time(
            method_function,
            input_image
        )

        results[image_name][method_name] = {
            "image": output,
            "time": elapsed_time
        }

        filename = (
            f"{image_name.lower()}_"
            f"{method_name.lower()}.jpg"
        )

        cv2.imwrite(
            str(OUTPUT_DIR / filename),
            output
        )


# =====================================
# 7. SAVE INPUT IMAGES
# =====================================

cv2.imwrite(
    str(OUTPUT_DIR / "original.jpg"),
    gray
)

cv2.imwrite(
    str(OUTPUT_DIR / "uneven_illumination.jpg"),
    uneven_image
)


# =====================================
# 8. PRINT RESULTS
# =====================================

print("\n========== Threshold Comparison ==========")

print(f"{'Input':<15}{'Method':<15}{'Time (ms)':<15}")
print("-" * 45)

for image_name in results:

    for method_name in results[image_name]:

        elapsed = results[image_name][method_name]["time"]

        print(
            f"{image_name:<15}"
            f"{method_name:<15}"
            f"{elapsed:<15.3f}"
        )


# =====================================
# 9. DISPLAY RESULTS
# =====================================

def resize_for_display(image, max_width=700, max_height=500):

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    return cv2.resize(
        image,
        (
            int(width * scale),
            int(height * scale)
        )
    )


display_items = [
    ("Original", gray),
    ("Uneven Illumination", uneven_image),
    ("Otsu - Original", results["Original"]["Otsu"]["image"]),
    ("Adaptive - Original", results["Original"]["Adaptive"]["image"]),
    ("Otsu - Uneven", results["Uneven"]["Otsu"]["image"]),
    ("Adaptive - Uneven", results["Uneven"]["Adaptive"]["image"])
]

for title, output in display_items:

    cv2.imshow(
        title,
        resize_for_display(output)
    )


print("\nPress any key to close windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()


# =====================================
# 10. SAVE REPORT
# =====================================

with open(
    OUTPUT_DIR / "report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("Threshold Comparison Experiment\n")
    file.write("=" * 40 + "\n\n")

    for image_name in results:

        file.write(f"Input: {image_name}\n")

        for method_name in results[image_name]:

            elapsed = results[image_name][method_name]["time"]

            file.write(
                f"{method_name}: {elapsed:.3f} ms\n"
            )

        file.write("\n")


print("\nExperiment completed successfully!")
print("Results saved in:", OUTPUT_DIR)
