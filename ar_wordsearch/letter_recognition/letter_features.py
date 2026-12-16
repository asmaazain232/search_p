
import cv2
import numpy as np


# ==========================================
# 1. Convert Image to Binary
# ==========================================

def prepare_binary(image):

    if image is None or image.size == 0:
        raise ValueError("Invalid character image!")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    # Otsu thresholding
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Make character foreground white
    # and background black.
    if cv2.countNonZero(binary) > binary.size / 2:
        binary = cv2.bitwise_not(binary)

    return binary


# ==========================================
# 2. Count Holes
# ==========================================

def count_holes(binary):

    contours, hierarchy = cv2.findContours(
        binary.copy(),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return 0

    hierarchy = hierarchy[0]

    holes = 0

    for contour_index in range(len(contours)):

        parent = hierarchy[contour_index][3]

        # A contour with a parent is an inner contour
        if parent != -1:
            holes += 1

    return holes


# ==========================================
# 3. Calculate Aspect Ratio
# ==========================================

def calculate_aspect_ratio(binary):

    points = cv2.findNonZero(binary)

    if points is None:
        return 0.0

    x, y, width, height = cv2.boundingRect(points)

    if height == 0:
        return 0.0

    return width / height


# ==========================================
# 4. Count Connected Components
# ==========================================

def count_components(binary):

    number, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    # Exclude background
    return number - 1


# ==========================================
# 5. Extract All Features
# ==========================================

def extract_features(image):

    binary = prepare_binary(image)

    features = {
        "holes": count_holes(binary),
        "aspect_ratio": calculate_aspect_ratio(binary),
        "components": count_components(binary)
    }

    return features


# ==========================================
# 6. Display Features
# ==========================================

def print_features(features):

    print("Character Features")
    print("-------------------------")

    print("Holes:", features["holes"])

    print(
        "Aspect Ratio:",
        f"{features['aspect_ratio']:.3f}"
    )

    print(
        "Connected Components:",
        features["components"]
    )
