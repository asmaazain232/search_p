import cv2
import numpy as np


# ==========================================
# 1. Motion Analyzer
# ==========================================

class MotionAnalyzer:
    """
    Decide if a frame is usable for reading letters.

    Signals:
    - blur_score: variance of the Laplacian.
      Motion blur lowers this value.
    - motion: mean absolute difference between consecutive frames.
    - shift: global shift between consecutive frames (phase correlation).
    - stable: not blurry, low motion, low shift.
    - stable_frames: how many consecutive stable frames were seen.
    - ready_to_read: the paper stayed still for min_stable_frames.
    """

    def __init__(
        self,
        blur_threshold=70.0,
        motion_threshold=1.8,
        shift_threshold=2.5,
        min_stable_frames=3,
        analysis_width=320,
        blur_normalize_width=640
    ):

        if blur_threshold < 0:
            raise ValueError("blur_threshold must be >= 0!")

        if motion_threshold < 0:
            raise ValueError("motion_threshold must be >= 0!")

        if shift_threshold < 0:
            raise ValueError("shift_threshold must be >= 0!")

        if min_stable_frames < 1:
            raise ValueError("min_stable_frames must be at least 1!")

        if analysis_width < 32:
            raise ValueError("analysis_width is too small!")

        if blur_normalize_width < 32:
            raise ValueError("blur_normalize_width is too small!")

        self.blur_threshold = blur_threshold
        self.motion_threshold = motion_threshold
        self.shift_threshold = shift_threshold
        self.min_stable_frames = min_stable_frames
        self.analysis_width = analysis_width
        self.blur_normalize_width = blur_normalize_width

        self.prev_small = None
        self.stable_frames = 0
        self.last_result = None

    # --------------------------------------
    # Helpers
    # --------------------------------------

    @staticmethod
    def to_gray(image):

        if image is None or image.size == 0:
            raise ValueError("Input image is empty or None!")

        if len(image.shape) == 2:
            return image.copy()

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def blur_score(self, frame):
        """
        Variance of the Laplacian. Low value = blurry image.
        The frame is resized to blur_normalize_width first, so the
        threshold does not depend on the camera resolution.
        """
        gray = self.to_gray(frame)

        height, width = gray.shape[:2]

        if width != self.blur_normalize_width:
            scale = self.blur_normalize_width / width
            gray = cv2.resize(
                gray,
                (
                    self.blur_normalize_width,
                    max(32, int(round(height * scale)))
                ),
                interpolation=(
                    cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                )
            )

        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def is_blurry(self, frame):
        return self.blur_score(frame) < self.blur_threshold

    # --------------------------------------
    # Synthetic motion blur (used in tests)
    # --------------------------------------

    @staticmethod
    def make_motion_blur_kernel(length=15, angle_deg=0.0):

        if length < 1:
            raise ValueError("length must be at least 1!")

        kernel = np.zeros((length, length), dtype=np.float32)
        center = (length - 1) / 2.0

        angle = np.deg2rad(angle_deg)
        dx = np.cos(angle)
        dy = np.sin(angle)

        for t in np.linspace(-center, center, length * 4):
            x = int(round(center + t * dx))
            y = int(round(center + t * dy))
            if 0 <= x < length and 0 <= y < length:
                kernel[y, x] += 1.0

        kernel /= kernel.sum()

        return kernel

    @classmethod
    def apply_motion_blur(cls, frame, length=15, angle_deg=0.0):
        kernel = cls.make_motion_blur_kernel(length, angle_deg)
        return cv2.filter2D(frame, -1, kernel)

    # --------------------------------------
    # Frame to frame motion
    # --------------------------------------

    def _small_gray(self, frame):

        gray = self.to_gray(frame)

        height, width = gray.shape[:2]
        scale = self.analysis_width / width

        new_width = self.analysis_width
        new_height = max(32, int(round(height * scale)))

        small = cv2.resize(
            gray,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        return cv2.GaussianBlur(small, (5, 5), 0)

    def frame_motion(self, prev_small, small):

        difference = cv2.absdiff(prev_small, small)
        mean_diff = float(difference.mean())

        shift = 0.0

        try:
            (dx, dy), response = cv2.phaseCorrelate(
                prev_small.astype(np.float32),
                small.astype(np.float32)
            )
            shift = float(np.hypot(dx, dy))
        except cv2.error:
            shift = 0.0

        return mean_diff, shift

    # --------------------------------------
    # Update with a new frame
    # --------------------------------------

    def update(self, frame):

        small = self._small_gray(frame)
        score = self.blur_score(frame)

        blurry = score < self.blur_threshold

        if (
            self.prev_small is None
            or self.prev_small.shape != small.shape
        ):
            mean_diff = 0.0
            shift = 0.0
        else:
            mean_diff, shift = self.frame_motion(self.prev_small, small)

        stable = (
            not blurry
            and mean_diff <= self.motion_threshold
            and shift <= self.shift_threshold
        )

        if stable:
            self.stable_frames += 1
        else:
            self.stable_frames = 0

        self.prev_small = small

        result = {
            "blur_score": round(score, 2),
            "blurry": bool(blurry),
            "motion": round(mean_diff, 3),
            "shift": round(shift, 3),
            "stable": bool(stable),
            "stable_frames": self.stable_frames,
            "ready_to_read": bool(
                stable and self.stable_frames >= self.min_stable_frames
            )
        }

        self.last_result = result

        return result

    # --------------------------------------
    # Reset
    # --------------------------------------

    def reset(self):
        self.prev_small = None
        self.stable_frames = 0
        self.last_result = None
