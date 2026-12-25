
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

OUTPUT_DIR = Path("motion_blur_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPEATS = 10

BLUR_STRENGTHS = [7, 15, 25]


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
# 3. CREATE MOTION BLUR KERNEL
# =====================================

def create_motion_kernel(size, direction):

    kernel = np.zeros((size, size), dtype=np.float32)

    if direction == "horizontal":
        kernel[size // 2, :] = 1.0

    elif direction == "vertical":
        kernel[:, size // 2] = 1.0

    elif direction == "diagonal":
        np.fill_diagonal(kernel, 1.0)

    else:
        raise ValueError("Unknown blur direction")

    kernel /= np.sum(kernel)

    return kernel


# =====================================
# 4. APPLY MOTION BLUR
# =====================================

def apply_motion_blur(image, size, direction):

    kernel = create_motion_kernel(size, direction)

    return cv2.filter2D(
        image,
        -1,
        kernel,
        borderType=cv2.BORDER_REPLICATE
    )


# =====================================
# 5. PSNR
# =====================================

def calculate_psnr(reference, result):

    mse = np.mean(
        (reference.astype(np.float32) -
         result.astype(np.float32)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


# =====================================
# 6. MEASURE TIME
# =====================================

def measure_time(function, *args):

    function(*args)  # Warm-up

    start = time.perf_counter()

    for _ in range(REPEATS):
        result = function(*args)

    end = time.perf_counter()

    average_time = (
        (end - start) / REPEATS
    ) * 1000

    return result, average_time


# =====================================
# 7. THRESHOLD METHODS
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
        31,
        10
    )


# =====================================
# 8. RUN EXPERIMENT
# =====================================

directions = [
    "horizontal",
    "vertical",
    "diagonal"
]

results = {}

for direction in directions:

    for strength in BLUR_STRENGTHS:

        name = f"{direction}_{strength}"

        blurred, blur_time = measure_time(
            apply_motion_blur,
            gray,
            strength,
            direction
        )

        psnr = calculate_psnr(gray, blurred)

        results[name] = {
            "image": blurred,
            "psnr": psnr,
            "blur_time": blur_time
        }

        # Save blurred image
        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}.jpg"),
            blurred
        )

        # Apply Otsu
        otsu, otsu_time = measure_time(
            apply_otsu,
            blurred
        )

        # Apply Adaptive
        adaptive, adaptive_time = measure_time(
            apply_adaptive,
            blurred
        )

        results[name]["otsu_time"] = otsu_time
        results[name]["adaptive_time"] = adaptive_time

        # Save threshold results
        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}_otsu.jpg"),
            otsu
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}_adaptive.jpg"),
            adaptive
        )


# =====================================
# 9. SAVE ORIGINAL
# =====================================

cv2.imwrite(
    str(OUTPUT_DIR / "original.jpg"),
    gray
)


# =====================================
# 10. PRINT RESULTS
# =====================================

print("\n========== Motion Blur Results ==========")

print(
    f"{'Test':<22}"
    f"{'PSNR':<12}"
    f"{'Blur ms':<12}"
    f"{'Otsu ms':<12}"
    f"{'Adaptive ms':<12}"
)

print("-" * 70)

for name, result in results.items():

    print(
        f"{name:<22}"
        f"{result['psnr']:<12.2f}"
        f"{result['blur_time']:<12.3f}"
        f"{result['otsu_time']:<12.3f}"
        f"{result['adaptive_time']:<12.3f}"
    )


# =====================================
# 11. DISPLAY BLURRED IMAGES
# =====================================

def resize_for_display(image, max_width=650, max_height=450):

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


cv2.imshow(
    "Original",
    resize_for_display(gray)
)

for name, result in results.items():

    cv2.imshow(
        name,
        resize_for_display(result["image"])
    )

print("\nPress any key to close windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()


# =====================================
# 12. SAVE REPORT
# =====================================

with open(
    OUTPUT_DIR / "report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("Motion Blur Experiment\n")
    file.write("=" * 50 + "\n\n")

    for name, result in results.items():

        file.write(f"Test: {name}\n")
        file.write(f"PSNR: {result['psnr']:.2f} dB\n")
        file.write(
            f"Blur Time: {result['blur_time']:.3f} ms\n"
        )
        file.write(
            f"Otsu Time: {result['otsu_time']:.3f} ms\n"
        )
        file.write(
            f"Adaptive Time: {result['adaptive_time']:.3f} ms\n\n"
        )


print("\nExperiment completed successfully!")
print("Results saved in:", OUTPUT_DIR)
