
import cv2
import numpy as np


def order_points(points):
    """
    Order four corner points:
    Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    """

    points = points.reshape(4, 2).astype(np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)

    # Sum of x and y coordinates
    sums = points.sum(axis=1)

    # Difference between y and x coordinates
    differences = np.diff(points, axis=1).reshape(4)

    # Order corners
    ordered[0] = points[np.argmin(sums)]          # Top-Left
    ordered[2] = points[np.argmax(sums)]          # Bottom-Right
    ordered[1] = points[np.argmin(differences)]   # Top-Right
    ordered[3] = points[np.argmax(differences)]   # Bottom-Left

    return ordered


def refine_corners(
    gray_image,
    corners,
    win_size=(10, 10),
    zero_zone=(-1, -1),
    criteria=None
):
    """
    Refine corner coordinates using subpixel accuracy.
    """

    if criteria is None:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

    corners_refine = corners.reshape(-1, 1, 2).copy()
    corners_refine = corners_refine.astype(np.float32)

    refined_corners = cv2.cornerSubPix(
        gray_image,
        corners_refine,
        winSize=win_size,
        zeroZone=zero_zone,
        criteria=criteria
    )

    return refined_corners.reshape(4, 2)
