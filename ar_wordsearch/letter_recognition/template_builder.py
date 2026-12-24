
import cv2
import numpy as np
import string
from pathlib import Path


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEMPLATE_DIR = BASE_DIR / "data" / "templates"

RESULTS_DIR = BASE_DIR / "results"

TEMPLATE_SIZE = 64

PADDING = 8

LETTERS = string.ascii_uppercase


# Four OpenCV font faces
FONTS = {
    "simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "duplex": cv2.FONT_HERSHEY_DUPLEX,
    "complex": cv2.FONT_HERSHEY_COMPLEX,
    "triplex": cv2.FONT_HERSHEY_TRIPLEX
}


# ==========================================
# 2. Normalize Character
# ==========================================

def normalize_character(image, output_size=64, padding=8):
    """
    Convert a character into a centered,
    fixed-size binary image.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid character image!")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    # Separate dark character from background
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Separate character from background using Connected Components
    number, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    if number <= 1:
        raise ValueError("No character detected!")

    # Keep the largest component and ignore small noise components
    best_label = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    character_mask = np.where(
        labels == best_label,
        255,
        0
    ).astype(np.uint8)

    x = stats[best_label, cv2.CC_STAT_LEFT]
    y = stats[best_label, cv2.CC_STAT_TOP]
    w = stats[best_label, cv2.CC_STAT_WIDTH]
    h = stats[best_label, cv2.CC_STAT_HEIGHT]

    character = character_mask[y:y+h, x:x+w]

    # Resize while preserving aspect ratio
    available_size = output_size - 2 * padding

    scale = min(
        available_size / w,
        available_size / h
    )

    new_width = max(1, round(w * scale))
    new_height = max(1, round(h * scale))

    resized = cv2.resize(
        character,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Center character on white canvas
    normalized = np.zeros(
        (output_size, output_size),
        dtype=np.uint8
    )

    normalized[:] = 0

    x_offset = (output_size - new_width) // 2
    y_offset = (output_size - new_height) // 2

    normalized[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Convert to black character on white background
    normalized = 255 - normalized

    return normalized


# ==========================================
# 2.b Normalize Camera Cell (T4)
# ==========================================

def normalize_camera_cell(image, output_size=64, padding=8):
    """
    Camera cell cleanup used by the fast matcher.

    Same output format as normalize_character (centered black letter on a
    white canvas), with two differences for live camera frames:
    - every real stroke is kept (union of the dark components), not only
      the largest component,
    - a long thin line touching the cell border (a piece of a grid line)
      is removed.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid cell image!")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    height, width = binary.shape

    number, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    if number <= 1:
        raise ValueError("No character detected!")

    keep = np.zeros_like(binary)

    for label in range(1, number):

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        touches_border = (
            x <= 1
            or y <= 1
            or x + w >= width - 1
            or y + h >= height - 1
        )

        thin_long = (
            (w > 0.6 * width and h < 0.35 * height)
            or (h > 0.6 * height and w < 0.35 * width)
        )

        if touches_border and thin_long:
            continue

        if area < 4:
            continue

        keep[labels == label] = 255

    ys, xs = np.where(keep > 0)

    if len(xs) == 0:
        raise ValueError("No character detected!")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    character = keep[y0:y1, x0:x1]

    char_width = x1 - x0
    char_height = y1 - y0

    available = output_size - 2 * padding
    scale = min(available / char_width, available / char_height)

    new_width = max(1, round(char_width * scale))
    new_height = max(1, round(char_height * scale))

    resized = cv2.resize(
        character,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((output_size, output_size), dtype=np.uint8)

    x_offset = (output_size - new_width) // 2
    y_offset = (output_size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return 255 - canvas


# ==========================================
# 3. Generate Single Letter Template
# ==========================================

def generate_template(letter, font, output_size=64):
    """
    Generate one template for a given letter and font.
    """

    canvas_size = 128

    canvas = np.full(
        (canvas_size, canvas_size),
        255,
        dtype=np.uint8
    )

    font_scale = 2.0
    thickness = 3

    (text_width, text_height), baseline = cv2.getTextSize(
        letter,
        font,
        font_scale,
        thickness
    )

    # Adjust scale if character is too large
    available_size = canvas_size - 24

    scale = min(
        1.0,
        available_size / max(text_width, text_height)
    )

    font_scale *= scale

    (text_width, text_height), baseline = cv2.getTextSize(
        letter,
        font,
        font_scale,
        thickness
    )

    x = (canvas_size - text_width) // 2

    y = (
        canvas_size
        + text_height
        - baseline
    ) // 2

    cv2.putText(
        canvas,
        letter,
        (x, y),
        font,
        font_scale,
        0,
        thickness,
        cv2.LINE_AA
    )

    return normalize_character(
        canvas,
        output_size,
        PADDING
    )


# ==========================================
# 4. Build All Templates
# ==========================================

def build_templates():

    TEMPLATE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total_templates = 0

    preview_images = []

    for letter in LETTERS:

        letter_dir = TEMPLATE_DIR / letter

        letter_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for font_name, font in FONTS.items():

            template = generate_template(
                letter,
                font,
                TEMPLATE_SIZE
            )

            filename = f"{letter}_{font_name}.png"

            output_path = letter_dir / filename

            cv2.imwrite(
                str(output_path),
                template
            )

            preview_images.append(
                (letter, font_name, template)
            )

            total_templates += 1

    print("================================")
    print("Template Builder Results")
    print("================================")

    print("Letters:", len(LETTERS))
    print("Fonts:", len(FONTS))
    print("Templates generated:", total_templates)

    print("Template size:",
          TEMPLATE_SIZE, "x", TEMPLATE_SIZE)

    print("Saved in:", TEMPLATE_DIR)

    # Save visual preview
    create_template_preview(preview_images)

    return total_templates


# ==========================================
# 5. Create Template Preview
# ==========================================

def create_template_preview(templates):

    rows = len(LETTERS)
    cols = len(FONTS)

    cell_size = 100

    preview = np.full(
        (rows * cell_size, cols * cell_size, 3),
        255,
        dtype=np.uint8
    )

    for index, (letter, font_name, image) in enumerate(templates):

        row = index // cols
        col = index % cols

        resized = cv2.resize(
            image,
            (64, 64)
        )

        y = row * cell_size + 5
        x = col * cell_size + 5

        preview[
            y:y+64,
            x:x+64
        ] = cv2.cvtColor(
            resized,
            cv2.COLOR_GRAY2BGR
        )

        cv2.putText(
            preview,
            font_name,
            (x, y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 0),
            1
        )

    preview_path = RESULTS_DIR / "template_preview.png"

    cv2.imwrite(
        str(preview_path),
        preview
    )

    print("Preview saved:", preview_path)


# ==========================================
# 6. Main
# ==========================================

if __name__ == "__main__":

    total = build_templates()

    assert total == 104

    print("\nTemplate Builder Completed Successfully!")
