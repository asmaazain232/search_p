
import cv2
import numpy as np

from .corner_processor import order_points


def warp_candidate(image, polygon):
    """
    Temporarily transform a candidate polygon into a square image.
    Used during candidate evaluation.
    """

    points = order_points(polygon)

    output_size = 600

    destination = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        points,
        destination
    )

    warped = cv2.warpPerspective(
        image,
        matrix,
        (output_size, output_size)
    )

    return warped


def perspective_transform(
    image,
    refined_corners,
    output_size=700
):
    """
    Apply the final perspective transformation.

    Returns:
        warped_grid: Rectified grid image
        H_original: Homography matrix
        H_inverse: Inverse homography matrix
    """

    destination_points = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)

    H_original = cv2.getPerspectiveTransform(
        refined_corners.astype(np.float32),
        destination_points
    )

    warped_grid = cv2.warpPerspective(
        image,
        H_original,
        (output_size, output_size)
    )

    H_inverse = np.linalg.inv(H_original)

    return warped_grid, H_original, H_inverse
