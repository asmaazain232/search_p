
import cv2
import numpy as np
import time
from pathlib import Path


# ==========================================
# 1. SETTINGS
# ==========================================

IMAGE_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "snapshot"
    / "snapshot_20261214_142156_532218.jpg"
)

OUTPUT_DIR = Path("uneven_illumination_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPEATS = 10

# Filter settings
GAUSSIAN_KERNEL = (3, 3)
MEDIAN_KERNEL = 5

BILATERAL_D = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75


# ==========================================
# 2. LOAD IMAGE
# ==========================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Image loaded successfully!")
print("Image shape:", gray.shape)


# ==========================================
# 3. CREATE UNEVEN ILLUMINATION
# ==========================================

def add_uneven_illumination(image):
    """
    Create a smooth illumination gradient
    from the left side to the right side.
    """

    height, width = image.shape

    # Horizontal illumination gradient:
    # Left side = 0.55
    # Right side = 1.25

    x = np.linspace(0.55, 1.25, width)
    illumination = np.tile(x, (height, 1))

    # Apply illumination
    result = image.astype(np.float32) * illumination

    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


uneven_image = add_uneven_illumination(gray)


# ==========================================
# 4. DEFINE FILTERS
# ==========================================

def apply_gaussian(image):
    return cv2.GaussianBlur(
        image,
        GAUSSIAN_KERNEL,
        0
    )


def apply_median(image):
    return cv2.medianBlur(
        image,
        MEDIAN_KERNEL
    )


def apply_bilateral(image):
    return cv2.bilateralFilter(
        image,
        BILATERAL_D,
        BILATERAL_SIGMA_COLOR,
        BILATERAL_SIGMA_SPACE
    )


filters = {
    "Gaussian": apply_gaussian,
    "Median": apply_median,
    "Bilateral": apply_bilateral
}


# ==========================================
# 5. PSNR
# ==========================================

def calculate_psnr(reference, result):
    mse = np.mean(
        (reference.astype(np.float32) -
         result.astype(np.float32)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


# ==========================================
# 6. MEASURE FILTER PERFORMANCE
# ==========================================

results = {}

for name, filter_function in filters.items():

    # Warm-up
    filter_function(uneven_image)

    # Measure execution time
    start = time.perf_counter()

    for _ in range(REPEATS):
        filtered = filter_function(uneven_image)

    end = time.perf_counter()

    average_time = (
        (end - start) / REPEATS
    ) * 1000

    # Calculate PSNR against original clean image
    psnr = calculate_psnr(gray, filtered)

    results[name] = {
        "image": filtered,
        "time": average_time,
        "psnr": psnr
    }

    # Save result
    cv2.imwrite(
        str(OUTPUT_DIR / f"{name.lower()}.jpg"),
        filtered
    )


# ==========================================
# 7. SAVE INPUT IMAGES
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "original.jpg"),
    gray
)

cv2.imwrite(
    str(OUTPUT_DIR / "uneven_illumination.jpg"),
    uneven_image
)


# ==========================================
# 8. PRINT RESULTS
# ==========================================

print("\n========== Uneven Illumination Test ==========")

print(
    f"{'Filter':<15}"
    f"{'PSNR (dB)':<15}"
    f"{'Time (ms)':<15}"
)

print("-" * 45)

for name, result in results.items():

    print(
        f"{name:<15}"
        f"{result['psnr']:<15.2f}"
        f"{result['time']:<15.3f}"
    )


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

def resize_for_display(image, max_width=700, max_height=500):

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
        (new_width, new_height)
    )


display_images = [
    ("Original", gray),
    ("Uneven Illumination", uneven_image),
    ("Gaussian", results["Gaussian"]["image"]),
    ("Median", results["Median"]["image"]),
    ("Bilateral", results["Bilateral"]["image"])
]

for name, img in display_images:

    cv2.imshow(
        name,
        resize_for_display(img)
    )

print("\nPress any key to close windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()


# ==========================================
# 10. SAVE REPORT
# ==========================================

report_path = OUTPUT_DIR / "report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("Uneven Illumination Experiment\n")
    file.write("=" * 40 + "\n\n")

    for name, result in results.items():

        file.write(f"Filter: {name}\n")
        file.write(
            f"PSNR: {result['psnr']:.2f} dB\n"
        )
        file.write(
            f"Average Time: {result['time']:.3f} ms\n\n"
        )

print("\nExperiment completed successfully!")
print("Results saved in:", OUTPUT_DIR)
