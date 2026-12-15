
import cv2
import numpy as np

from .corner_processor import order_points, refine_corners
from .perspective_transformer import (
    warp_candidate,
    perspective_transform
)
from .dimension_detector import projection_regularity
from .candidate_validator import (
    remove_duplicate_candidates,
    validate_grid_candidates
)
from .cell_mapper import create_cell_map


class GridDetector:

    def __init__(
        self,
        min_area_ratio=0.01,
        min_grid_score=0.85,
        iou_threshold=0.90,
        min_rows=6,
        min_columns=6,
        candidate_warp_size=600,
        final_warp_size=700
    ):

        self.min_area_ratio = min_area_ratio
        self.min_grid_score = min_grid_score
        self.iou_threshold = iou_threshold
        self.min_rows = min_rows
        self.min_columns = min_columns

        self.candidate_warp_size = candidate_warp_size
        self.final_warp_size = final_warp_size

    def preprocess(self, image):

        if image is None:
            raise ValueError("Input image is None!")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        return gray, blurred, edges

    def find_contours(self, edges):

        contours, hierarchy = cv2.findContours(
            edges,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        return contours

    def extract_candidates(self, image, contours):

        image_area = image.shape[0] * image.shape[1]

        candidates = []

        for contour in contours:

            perimeter = cv2.arcLength(
                contour,
                True
            )

            approx = cv2.approxPolyDP(
                contour,
                0.02 * perimeter,
                True
            )

            # Candidate must be a quadrilateral
            if len(approx) != 4:
                continue

            # Candidate must be convex
            if not cv2.isContourConvex(approx):
                continue

            area = cv2.contourArea(approx)

            # Reject very small candidates
            if area < self.min_area_ratio * image_area:
                continue

            # Warp candidate for evaluation
            warped = warp_candidate(
                image,
                approx
            )

            # Convert to grayscale
            warped_gray = cv2.cvtColor(
                warped,
                cv2.COLOR_BGR2GRAY
            )

            # Otsu threshold
            _, binary = cv2.threshold(
                warped_gray,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )

            # Evaluate row and column regularity
            score, h_peaks, v_peaks = projection_regularity(
                binary
            )

            candidates.append(
                (
                    score,
                    area,
                    approx,
                    warped,
                    binary
                )
            )

        return candidates

    def detect(self, image, save_homography=True):

        if image is None:
            raise ValueError("Input image is None!")

        # 1. Preprocessing
        gray, blurred, edges = self.preprocess(image)

        # 2. Find contours
        contours = self.find_contours(edges)

        # 3. Extract quadrilateral candidates
        candidates = self.extract_candidates(
            image,
            contours
        )

        if not candidates:
            return {
                "success": False,
                "message": "No grid candidates found"
            }

        # 4. Remove duplicate candidates
        candidates = remove_duplicate_candidates(
            candidates,
            iou_threshold=self.iou_threshold
        )

        # 5. Validate candidates
        valid_candidates = validate_grid_candidates(
            candidates,
            projection_function=projection_regularity,
            min_grid_score=self.min_grid_score,
            min_rows=self.min_rows,
            min_columns=self.min_columns
        )

        if not valid_candidates:
            return {
                "success": False,
                "message": "No valid grid detected"
            }

        # 6. Select the candidate with highest score
        best_candidate = max(
            valid_candidates,
            key=lambda item: item[0]
        )

        score, area, polygon, candidate_warped, binary = best_candidate

        # 7. Order corners
        corners = order_points(polygon)

        # 8. Refine corners
        refined_corners = refine_corners(
            gray,
            corners,
            win_size=(10, 10),
            zero_zone=(-1, -1),
            criteria=(
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )
        )

        # 9. Perspective transformation
        warped_grid, H_original, H_inverse = perspective_transform(
            image,
            refined_corners,
            output_size=self.final_warp_size
        )

        # 10. Detect dimensions on final warped grid
        warped_gray = cv2.cvtColor(
            warped_grid,
            cv2.COLOR_BGR2GRAY
        )

        _, final_binary = cv2.threshold(
            warped_gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        final_score, h_peaks, v_peaks = projection_regularity(
            final_binary
        )

        rows = len(h_peaks)
        columns = len(v_peaks)

        # Reject if final grid dimensions are insufficient
        if rows < self.min_rows or columns < self.min_columns:

            return {
                "success": False,
                "message": "Grid dimensions could not be detected reliably"
            }

        # 11. Create cell map
        cell_map = create_cell_map(
            warped_grid,
            rows,
            columns,
            H_inverse
        )

        # 12. Save homography information
        if save_homography:

            np.savez(
                "homography_data.npz",
                H_original=H_original,
                H_inverse=H_inverse,
                refined_corners=refined_corners,
                rows=rows,
                columns=columns
            )

        # 13. Return all results
        return {
            "success": True,
            "score": score,
            "final_score": final_score,
            "area": area,
            "corners": corners,
            "refined_corners": refined_corners,
            "warped_grid": warped_grid,
            "binary": final_binary,
            "rows": rows,
            "columns": columns,
            "cell_map": cell_map,
            "H_original": H_original,
            "H_inverse": H_inverse,
            "candidates_count": len(candidates),
            "valid_candidates_count": len(valid_candidates)
        }
