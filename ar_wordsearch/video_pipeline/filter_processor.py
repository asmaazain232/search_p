
import cv2


class FilterProcessor:
    """
    Apply image denoising filters.

    Supported filters:
    - Gaussian Blur
    - Median Blur
    - Bilateral Filter
    """

    def __init__(
        self,
        gaussian_kernel=(3, 3),
        median_kernel=5,
        bilateral_d=9,
        bilateral_sigma_color=75,
        bilateral_sigma_space=75
    ):

        # Validate Gaussian kernel
        if (
            len(gaussian_kernel) != 2
            or gaussian_kernel[0] <= 0
            or gaussian_kernel[1] <= 0
            or gaussian_kernel[0] % 2 == 0
            or gaussian_kernel[1] % 2 == 0
        ):
            raise ValueError(
                "Gaussian kernel dimensions must be positive odd numbers."
            )

        # Validate Median kernel
        if median_kernel <= 1 or median_kernel % 2 == 0:
            raise ValueError(
                "Median kernel must be an odd number greater than 1."
            )

        if bilateral_d <= 0:
            raise ValueError(
                "Bilateral diameter must be greater than zero."
            )

        if bilateral_sigma_color <= 0 or bilateral_sigma_space <= 0:
            raise ValueError(
                "Bilateral sigma values must be greater than zero."
            )

        self.gaussian_kernel = gaussian_kernel
        self.median_kernel = median_kernel

        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space

        self.available_filters = [
            "gaussian",
            "median",
            "bilateral"
        ]

    # --------------------------------------
    # Validate input
    # --------------------------------------

    @staticmethod
    def _validate_image(image):

        if image is None or image.size == 0:
            raise ValueError("Input image is empty or None.")

    # --------------------------------------
    # Gaussian Filter
    # --------------------------------------

    def apply_gaussian(self, image):

        self._validate_image(image)

        return cv2.GaussianBlur(
            image,
            self.gaussian_kernel,
            0
        )

    # --------------------------------------
    # Median Filter
    # --------------------------------------

    def apply_median(self, image):

        self._validate_image(image)

        return cv2.medianBlur(
            image,
            self.median_kernel
        )

    # --------------------------------------
    # Bilateral Filter
    # --------------------------------------

    def apply_bilateral(self, image):

        self._validate_image(image)

        return cv2.bilateralFilter(
            image,
            self.bilateral_d,
            self.bilateral_sigma_color,
            self.bilateral_sigma_space
        )

    # --------------------------------------
    # Apply selected filter
    # --------------------------------------

    def process(self, image, filter_type="gaussian"):

        self._validate_image(image)

        if filter_type == "gaussian":

            return self.apply_gaussian(image)

        elif filter_type == "median":

            return self.apply_median(image)

        elif filter_type == "bilateral":

            return self.apply_bilateral(image)

        else:

            raise ValueError(
                f"Unknown filter: {filter_type}. "
                f"Available filters: {self.available_filters}"
            )

    # --------------------------------------
    # Apply all filters
    # --------------------------------------

    def process_all(self, image):

        self._validate_image(image)

        return {
            "original": image.copy(),
            "gaussian": self.apply_gaussian(image),
            "median": self.apply_median(image),
            "bilateral": self.apply_bilateral(image)
        }