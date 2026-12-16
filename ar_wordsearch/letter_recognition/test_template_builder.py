
import cv2
from pathlib import Path

from letter_recognition.template_builder import (
    build_templates,
    TEMPLATE_DIR,
    LETTERS,
    FONTS,
    TEMPLATE_SIZE
)


# ==========================================
# 1. Generate Templates
# ==========================================

total = build_templates()


# ==========================================
# 2. Check Total Templates
# ==========================================

expected_total = len(LETTERS) * len(FONTS)

assert total == expected_total, (
    f"Expected {expected_total}, got {total}"
)

print("\nTotal templates check passed!")


# ==========================================
# 3. Check Every Letter
# ==========================================

for letter in LETTERS:

    letter_dir = TEMPLATE_DIR / letter

    assert letter_dir.exists(), (
        f"Missing directory: {letter}"
    )

    files = list(letter_dir.glob("*.png"))

    assert len(files) == len(FONTS), (
        f"Incorrect number of templates for {letter}"
    )

print("All 26 letter directories exist!")


# ==========================================
# 4. Check Image Dimensions
# ==========================================

for letter in LETTERS:

    for font_name in FONTS:

        filename = f"{letter}_{font_name}.png"

        image_path = TEMPLATE_DIR / letter / filename

        template = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        assert template is not None, (
            f"Could not read {filename}"
        )

        assert template.shape == (
            TEMPLATE_SIZE,
            TEMPLATE_SIZE
        ), (
            f"Incorrect size: {filename}"
        )

        # Check that the image contains a character
        assert cv2.countNonZero(
            255 - template
        ) > 0, (
            f"Empty template: {filename}"
        )

print("All template dimensions are correct!")
print("All templates contain visible characters!")


# ==========================================
# 5. Final Result
# ==========================================

print("\n================================")
print("Template Builder Test Passed!")
print("================================")

print("Total templates:", expected_total)
print("Letters:", len(LETTERS))
print("Fonts:", len(FONTS))
