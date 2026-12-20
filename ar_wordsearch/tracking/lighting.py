import cv2
import numpy as np


# ==========================================
# 1. Illumination Normalizer
# ==========================================

class IlluminationNormalizer:
    """
    Handle uneven lighting and shadows.

    Steps:
    1. Background normalization:
       divide the image by a large blurred copy of itself.
       Slow brightness changes (light gradient, shadow) are removed,
       sharp dark letters stay.
    2. CLAHE: local contrast enhancement.
    3. Threshold:
       adaptive threshold for local changes,
       Otsu threshold after normalization for solid dark regions.
    """

    def __init__(
        self,
        clahe_clip_limit=2.0,
        clahe_grid=(8, 8),
        background_ratio=0.08,
        adaptive_block=31,
        adaptive_c=10
    ):

        if clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be > 0!")

        if not 0 < background_ratio < 1:
            raise ValueError("background_ratio must be in (0, 1)!")

        if adaptive_block < 3 or adaptive_block % 2 == 0:
            raise ValueError("adaptive_block must be an odd number >= 3!")

        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid = tuple(clahe_grid)
        self.background_ratio = background_ratio
        self.adaptive_block = adaptive_block
        self.adaptive_c = adaptive_c

        self.clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_grid
        )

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

    # --------------------------------------
    # CLAHE
    # --------------------------------------

    def apply_clahe(self, gray):
        gray = self.to_gray(gray)
        return self.clahe.apply(gray)

    # --------------------------------------
    # Background normalization
    # --------------------------------------

    def normalize_background(self, gray):

        gray = self.to_gray(gray)

        height, width = gray.shape[:2]

        size = int(max(31, self.background_ratio * min(height, width)))
        if size % 2 == 0:
            size += 1

        background = cv2.GaussianBlur(gray, (size, size), 0)

        # Divide: dark letters stay dark, paper becomes flat white
        normalized = cv2.divide(gray, background, scale=255)

        return normalized

    # --------------------------------------
    # Flatten for the letter reader (T3)
    # --------------------------------------

    def flatten_for_reader(self, image):
        """
        Return a flat grayscale image (dark letters, white paper)
        that can be passed directly to GridReader / LetterReader.
        """
        gray = self.to_gray(image)
        normalized = self.normalize_background(gray)
        return self.apply_clahe(normalized)

    # --------------------------------------
    # Thresholds
    # --------------------------------------

    def otsu_threshold(self, gray):

        gray = self.to_gray(gray)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        return binary

    def adaptive_threshold(self, gray, block_size=None, c=None):

        gray = self.to_gray(gray)

        block = self.adaptive_block if block_size is None else block_size
        offset = self.adaptive_c if c is None else c

        if block < 3 or block % 2 == 0:
            block += 1 - (block % 2)

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            offset
        )

        return binary

    # --------------------------------------
    # Binarize
    # --------------------------------------

    def binarize(self, image, method="adaptive", normalize=True):
        """
        Return a binary image where ink is white (255).
        method: "adaptive" or "otsu"
        """

        gray = self.to_gray(image)

        if normalize:
            gray = self.normalize_background(gray)
            gray = self.apply_clahe(gray)

        if method == "adaptive":
            return self.adaptive_threshold(gray)

        if method == "otsu":
            return self.otsu_threshold(gray)

        raise ValueError(f"Unknown threshold method: {method}")

    # --------------------------------------
    # Full result
    # --------------------------------------

    def process(self, image, method="adaptive"):

        gray = self.to_gray(image)
        normalized = self.apply_clahe(
            self.normalize_background(gray)
        )
        binary = self.binarize(gray, method=method, normalize=True)

        return {
            "gray": gray,
            "normalized": normalized,
            "binary": binary
        }
