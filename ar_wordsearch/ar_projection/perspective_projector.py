"""Project a rectified-grid overlay back onto the original camera frame."""

import cv2
import numpy as np


class PerspectiveProjector:
    """Use T4 PoseTracker.H_from_warp (canonical grid -> camera frame)."""

    def __init__(self, alpha=0.78):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        self.alpha = float(alpha)

    def composite(self, frame, overlay, alpha_mask, H_from_warp):
        if frame is None or frame.size == 0:
            raise ValueError("Camera frame is empty.")
        if overlay is None or alpha_mask is None:
            return frame.copy()
        if H_from_warp is None:
            return frame.copy()

        height, width = frame.shape[:2]
        if overlay.shape[:2] != alpha_mask.shape[:2]:
            raise ValueError("Overlay and alpha mask dimensions must match.")

        H = np.asarray(H_from_warp, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError("H_from_warp must be a finite 3x3 matrix.")

        projected_color = cv2.warpPerspective(
            overlay, H, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        projected_alpha = cv2.warpPerspective(
            alpha_mask, H, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        ).astype(np.float32) / 255.0

        weight = np.clip(projected_alpha * self.alpha, 0.0, 1.0)[..., None]
        blended = (
            frame.astype(np.float32) * (1.0 - weight)
            + projected_color.astype(np.float32) * weight
        )
        return np.clip(blended, 0, 255).astype(np.uint8)
