
import cv2

from .filter_processor import FilterProcessor


class FramePreprocessor:
    """
    Prepare video frames for computer vision processing.

    Responsibilities:
    - Validate input frames.
    - Preserve original image.
    - Convert BGR to Grayscale.
    - Apply selected denoising filter.
    - Resize image for faster grid detection.
    """

    def __init__(
        self,
        max_width=800,
        filter_processor=None,
        default_filter="gaussian"
    ):

        if max_width <= 0:
            raise ValueError("max_width must be greater than zero.")

        self.max_width = max_width

        # Reuse FilterProcessor instead of duplicating filter code
        self.filter_processor = (
            filter_processor
            if filter_processor is not None
            else FilterProcessor()
        )

        self.default_filter = default_filter

        if default_filter not in self.filter_processor.available_filters:
            raise ValueError(
                f"Unknown default filter: {default_filter}"
            )

    # --------------------------------------
    # Convert BGR to Grayscale
    # --------------------------------------

    def to_grayscale(self, frame):

        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        if len(frame.shape) == 2:
            return frame.copy()

        if len(frame.shape) == 3 and frame.shape[2] == 3:

            return cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        if len(frame.shape) == 3 and frame.shape[2] == 4:

            return cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2GRAY
            )

        raise ValueError(
            f"Unsupported image shape: {frame.shape}"
        )

    # --------------------------------------
    # Resize for detection
    # --------------------------------------

    def resize_for_detection(self, frame):

        if frame is None or frame.size == 0:
            raise ValueError("Input image is empty or None.")

        height, width = frame.shape[:2]

        if width <= self.max_width:
            return frame.copy()

        scale = self.max_width / width

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        return resized

    # --------------------------------------
    # Main preprocessing function
    # --------------------------------------

    def process(self, frame, filter_type=None):

        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        # Preserve original frame
        original = frame.copy()

        # Convert to grayscale
        gray = self.to_grayscale(original)

        # Select filter
        selected_filter = (
            filter_type
            if filter_type is not None
            else self.default_filter
        )

        # Apply filter through FilterProcessor
        processed = self.filter_processor.process(
            gray,
            selected_filter
        )

        # Resize for grid detection
        detection_gray = self.resize_for_detection(
            processed
        )

        return {
            "original": original,
            "gray": gray,
            "processed": processed,
            "detection_gray": detection_gray
        }
