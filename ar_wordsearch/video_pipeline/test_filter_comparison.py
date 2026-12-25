
import cv2
import numpy as np
import time
from pathlib import Path

from video_pipeline import FilterProcessor


# ======================================
# 1. Configuration
# ======================================

# ضع مسار الصورة النظيفة هنا
IMAGE_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "snapshot"
    / "snapshot_20261214_142156_532218.jpg"
)

OUTPUT_DIR = Path("filter_comparison_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOISE_SIGMA = 20
REPEAT_COUNT = 10


# ======================================
# 2. Load Ground Truth
# ======================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

original = cv2.imread(str(IMAGE_PATH))

if original is None:
    raise ValueError("Could not load reference image!")

# Convert to grayscale
ground_truth = cv2.cvtColor(
    original,
    cv2.COLOR_BGR2GRAY
)

print("Image loaded successfully!")
print("Image shape:", ground_truth.shape)


# ======================================
# 3. Add Gaussian Noise
# ======================================

np.random.seed(42)

noise = np.random.normal(
    loc=0,
    scale=NOISE_SIGMA,
    size=ground_truth.shape
)

noisy_image = np.clip(
    ground_truth.astype(np.float32) + noise,
    0,
    255
).astype(np.uint8)

cv2.imwrite(
    str(OUTPUT_DIR / "noisy_image.png"),
    noisy_image
)


# ======================================
# 4. Initialize Filters
# ======================================

filter_processor = FilterProcessor(
    gaussian_kernel=(3, 3),
    median_kernel=5,
    bilateral_d=9,
    bilateral_sigma_color=75,
    bilateral_sigma_space=75
)


# ======================================
# 5. PSNR Function
# ======================================

def calculate_psnr(reference, processed):

    mse = np.mean(
        (reference.astype(np.float64) -
         processed.astype(np.float64)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


# ======================================
# 6. Apply Filters and Measure Time
# ======================================

filter_names = [
    "gaussian",
    "median",
    "bilateral"
]

results = {}

for filter_name in filter_names:

    # Warm-up
    filter_processor.process(
        noisy_image,
        filter_name
    )

    # Measure repeated execution
    times = []

    for _ in range(REPEAT_COUNT):

        start = time.perf_counter()

        filtered_image = filter_processor.process(
            noisy_image,
            filter_name
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    average_time = np.mean(times)

    psnr = calculate_psnr(
        ground_truth,
        filtered_image
    )

    results[filter_name] = {
        "image": filtered_image,
        "psnr": psnr,
        "time": average_time
    }

    cv2.imwrite(
        str(OUTPUT_DIR / f"{filter_name}.png"),
        filtered_image
    )


# ======================================
# 7. Display Comparison Results
# ======================================

print("\n========== Filter Comparison ==========")

print(f"{'Filter':<15}{'PSNR (dB)':<15}{'Time (ms)':<15}")

print("-" * 45)

for name, result in results.items():

    print(
        f"{name:<15}"
        f"{result['psnr']:<15.2f}"
        f"{result['time']:<15.3f}"
    )


# ======================================
# 8. Save Comparison Report
# ======================================

report_path = OUTPUT_DIR / "results.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("Filter Comparison Results\n")
    file.write("=========================\n\n")

    file.write(f"Noise Sigma: {NOISE_SIGMA}\n")
    file.write(f"Image Shape: {ground_truth.shape}\n\n")

    for name, result in results.items():

        file.write(f"Filter: {name}\n")
        file.write(f"PSNR: {result['psnr']:.3f} dB\n")
        file.write(f"Average Time: {result['time']:.3f} ms\n\n")



# ======================================
# 9. Visual Comparison
# ======================================

def resize_for_display(image, max_width=500, max_height=600):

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


display_images = [
    ("Ground Truth", ground_truth),
    ("Noisy Image", noisy_image),
    ("Gaussian", results["gaussian"]["image"]),
    ("Median", results["median"]["image"]),
    ("Bilateral", results["bilateral"]["image"])
]

for title, image in display_images:

    display_image = resize_for_display(image)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    cv2.resizeWindow(
        title,
        display_image.shape[1],
        display_image.shape[0]
    )

    cv2.imshow(title, display_image)


print("\nPress any key to close windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nExperiment completed successfully!")
print("Results saved in:", OUTPUT_DIR)
