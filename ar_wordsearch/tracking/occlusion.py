import cv2
import numpy as np

from .lighting import IlluminationNormalizer


# ==========================================
# 1. Occlusion Detector
# ==========================================

class OcclusionDetector:
    """
    Find grid cells covered by a hand or a pen.

    The detector works on the warped grid (T2 output) and uses
    three classical signals:

    1. Cell ink ratio:
       a letter fills a small part of its cell. A cell almost fully
       dark (covered by a hand or a pen) has a very high ink ratio.
    2. Large connected components:
       a dark blob that covers a big part of several cells is not a letter.
    3. Skin color mask (optional):
       the hand is detected in the original frame with YCrCb thresholds
       and projected to the warped grid with the frame -> warped homography.

    Result: a boolean mask (rows x columns) of covered cells, plus the
    covered ratio. When the covered ratio is within max_occlusion_ratio
    (about 25% of the cells) the system keeps tracking and keeps the
    previous letters for the covered cells.
    """

    def __init__(
        self,
        max_occlusion_ratio=0.25,
        solid_ink_ratio=0.55,
        component_cover_ratio=0.35,
        skin_cell_ratio=0.35,
        cell_margin_ratio=0.10,
        skin_cr_range=(133, 173),
        skin_cb_range=(77, 127)
    ):

        if not 0 < max_occlusion_ratio <= 1:
            raise ValueError("max_occlusion_ratio must be in (0, 1]!")

        if not 0 < solid_ink_ratio <= 1:
            raise ValueError("solid_ink_ratio must be in (0, 1]!")

        if not 0 < component_cover_ratio <= 1:
            raise ValueError("component_cover_ratio must be in (0, 1]!")

        if not 0 < skin_cell_ratio <= 1:
            raise ValueError("skin_cell_ratio must be in (0, 1]!")

        self.max_occlusion_ratio = max_occlusion_ratio
        self.solid_ink_ratio = solid_ink_ratio
        self.component_cover_ratio = component_cover_ratio
        self.skin_cell_ratio = skin_cell_ratio
        self.cell_margin_ratio = cell_margin_ratio
        self.skin_cr_range = skin_cr_range
        self.skin_cb_range = skin_cb_range

        self.normalizer = IlluminationNormalizer()

    # --------------------------------------
    # Skin mask in the original frame
    # --------------------------------------

    def skin_mask(self, frame):

        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]

        mask = (
            (cr >= self.skin_cr_range[0])
            & (cr <= self.skin_cr_range[1])
            & (cb >= self.skin_cb_range[0])
            & (cb <= self.skin_cb_range[1])
        )

        return mask.astype(np.uint8) * 255

    # --------------------------------------
    # Cell grid helper
    # --------------------------------------

    @staticmethod
    def _cell_bounds(row, col, rows, cols, height, width, margin_ratio):

        cell_height = height / rows
        cell_width = width / cols

        x1 = int(round(col * cell_width))
        x2 = int(round((col + 1) * cell_width))
        y1 = int(round(row * cell_height))
        y2 = int(round((row + 1) * cell_height))

        margin_x = int(round(cell_width * margin_ratio))
        margin_y = int(round(cell_height * margin_ratio))

        return (
            x1 + margin_x,
            y1 + margin_y,
            max(x1 + margin_x + 1, x2 - margin_x),
            max(y1 + margin_y + 1, y2 - margin_y)
        )

    # --------------------------------------
    # Detect occluded cells
    # --------------------------------------

    def detect(self, warped_grid, rows, cols, frame=None, H_to_warp=None):

        if warped_grid is None:
            raise ValueError("Warped grid is None!")

        if rows <= 0 or cols <= 0:
            raise ValueError("Rows and columns must be positive!")

        height, width = warped_grid.shape[:2]

        # Binary image: ink is white. Otsu after background
        # normalization keeps solid dark blobs white.
        binary = self.normalizer.binarize(
            warped_grid,
            method="otsu",
            normalize=True
        )

        ink = (binary > 0).astype(np.uint8)

        cell_ink = np.zeros((rows, cols), dtype=np.float32)

        for row in range(rows):
            for col in range(cols):

                x1, y1, x2, y2 = self._cell_bounds(
                    row, col, rows, cols, height, width,
                    self.cell_margin_ratio
                )

                region = ink[y1:y2, x1:x2]

                if region.size > 0:
                    cell_ink[row, col] = float(region.mean())

        # Signal 1: solid dark cell
        covered = cell_ink >= self.solid_ink_ratio

        # Signal 2: large connected component across cells
        number, labels, stats, _ = cv2.connectedComponentsWithStats(
            ink,
            connectivity=8
        )

        if number > 1:

            cell_area = (height / rows) * (width / cols)
            min_component_area = 0.9 * cell_area

            for label in range(1, number):

                area = stats[label, cv2.CC_STAT_AREA]

                if area < min_component_area:
                    continue

                component = (labels == label)

                for row in range(rows):
                    for col in range(cols):

                        x1, y1, x2, y2 = self._cell_bounds(
                            row, col, rows, cols, height, width,
                            self.cell_margin_ratio
                        )

                        region = component[y1:y2, x1:x2]

                        if region.size == 0:
                            continue

                        if region.mean() >= self.component_cover_ratio:
                            covered[row, col] = True

        # Signal 3: skin color from the original frame
        skin_ratio = np.zeros((rows, cols), dtype=np.float32)

        if frame is not None and H_to_warp is not None:

            skin = self.skin_mask(frame)

            warped_skin = cv2.warpPerspective(
                skin,
                H_to_warp,
                (width, height),
                flags=cv2.INTER_NEAREST
            )

            skin_binary = (warped_skin > 0).astype(np.uint8)

            for row in range(rows):
                for col in range(cols):

                    x1, y1, x2, y2 = self._cell_bounds(
                        row, col, rows, cols, height, width,
                        self.cell_margin_ratio
                    )

                    region = skin_binary[y1:y2, x1:x2]

                    if region.size > 0:
                        skin_ratio[row, col] = float(region.mean())
                        if skin_ratio[row, col] >= self.skin_cell_ratio:
                            covered[row, col] = True

        covered = covered.astype(bool)

        occluded_cells = [
            (row, col)
            for row in range(rows)
            for col in range(cols)
            if covered[row, col]
        ]

        total_cells = rows * cols
        covered_ratio = len(occluded_cells) / total_cells

        return {
            "mask": covered,
            "occluded_cells": occluded_cells,
            "covered_count": len(occluded_cells),
            "total_cells": total_cells,
            "covered_ratio": round(float(covered_ratio), 4),
            "within_limit": bool(
                covered_ratio <= self.max_occlusion_ratio
            ),
            "skin_detected": bool((skin_ratio >= self.skin_cell_ratio).any()),
            "cell_ink_ratios": np.round(cell_ink, 3)
        }


# ==========================================
# 2. Helpers
# ==========================================

def merge_occluded_letters(previous_letters, new_letters, mask):
    """
    Keep the previous letter for every covered cell.
    Works on 2D lists of rows x cols.
    """

    if len(previous_letters) != len(new_letters):
        raise ValueError("Letter matrices have different sizes!")

    merged = []

    for row in range(len(new_letters)):
        merged_row = []
        for col in range(len(new_letters[row])):
            if mask[row][col]:
                merged_row.append(previous_letters[row][col])
            else:
                merged_row.append(new_letters[row][col])
        merged.append(merged_row)

    return merged


def rotate_mask(mask, rotation):
    """
    Rotate a cell mask (or any 2D grid) with the same rotation
    convention used by OrientationResolver (clockwise 90 degrees steps).
    """

    return np.rot90(np.asarray(mask), k=-rotation).copy()
