"""Draw word-search results on a transparent, rectified-grid overlay."""

import cv2
import numpy as np

PALETTE = (
    (40, 210, 90), (230, 150, 35), (210, 70, 220), (40, 190, 240),
    (220, 220, 40), (80, 120, 245), (180, 90, 40), (80, 210, 210),
)


class OverlayRenderer:
    """Create a transparent overlay in the same coordinates as T3's grid."""

    def __init__(self, alpha=0.78, thickness_ratio=0.014):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        if thickness_ratio <= 0:
            raise ValueError("thickness_ratio must be positive.")
        self.alpha = float(alpha)
        self.thickness_ratio = float(thickness_ratio)
        self.word_colors = {}

    def _color_for(self, word, index):
        if word not in self.word_colors:
            self.word_colors[word] = PALETTE[index % len(PALETTE)]
        return self.word_colors[word]

    @staticmethod
    def _cell_center(row, col, rows, columns, width, height):
        return (
            int(round((col + 0.5) * width / float(columns))),
            int(round((row + 0.5) * height / float(rows))),
        )

    @staticmethod
    def _draw_dashed_line(image, alpha_mask, p1, p2, color, thickness, alpha):
        x1, y1 = p1
        x2, y2 = p2
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 1:
            radius = max(2, thickness // 2)
            cv2.circle(image, p1, radius, color, -1, cv2.LINE_AA)
            cv2.circle(alpha_mask, p1, radius, int(alpha * 255), -1, cv2.LINE_AA)
            return
        dash, gap = max(5, thickness * 2), max(3, thickness)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash)
            a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
            b = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)
            cv2.line(alpha_mask, a, b, int(alpha * 255), thickness, cv2.LINE_AA)
            pos += dash + gap

    def render(self, size, rows, columns, results, occlusion_mask=None):
        """Return BGR overlay, alpha mask, and word->BGR color map."""
        if isinstance(size, int):
            height = width = int(size)
        else:
            width, height = int(size[0]), int(size[1])
        if width <= 0 or height <= 0 or rows <= 0 or columns <= 0:
            raise ValueError("Grid size, rows and columns must be positive.")

        overlay = np.zeros((height, width, 3), dtype=np.uint8)
        alpha_mask = np.zeros((height, width), dtype=np.uint8)
        thickness = max(3, int(round(min(width, height) * self.thickness_ratio)))
        radius = max(4, thickness // 2)

        mask = None
        if occlusion_mask is not None:
            mask = np.asarray(occlusion_mask, dtype=bool)
            if mask.shape != (rows, columns):
                raise ValueError(
                    f"Occlusion mask shape {mask.shape} does not match {(rows, columns)}."
                )

        for index, item in enumerate(results or []):
            if not item.get("found", False):
                continue
            word = str(item.get("word", f"word_{index}")).upper()
            cells = item.get("cells") or []
            if not cells:
                continue
            color = self._color_for(word, index)
            valid = [
                (int(r), int(c)) for r, c in cells
                if 0 <= int(r) < rows and 0 <= int(c) < columns
            ]
            runs, current = [], []
            for row, col in valid:
                point = self._cell_center(row, col, rows, columns, width, height)
                covered = mask[row, col] if mask is not None else False
                if covered:
                    if current:
                        runs.append(current)
                        current = []
                else:
                    current.append(point)
            if current:
                runs.append(current)

            doubtful = bool(item.get("doubtful", False))
            for run in runs:
                if len(run) == 1:
                    cv2.circle(overlay, run[0], radius, color, -1, cv2.LINE_AA)
                    cv2.circle(alpha_mask, run[0], radius, int(self.alpha * 255), -1, cv2.LINE_AA)
                else:
                    for p1, p2 in zip(run, run[1:]):
                        if doubtful:
                            self._draw_dashed_line(
                                overlay, alpha_mask, p1, p2,
                                color, thickness, self.alpha
                            )
                        else:
                            cv2.line(overlay, p1, p2, color, thickness, cv2.LINE_AA)
                            cv2.line(alpha_mask, p1, p2, int(self.alpha * 255), thickness, cv2.LINE_AA)
                    for point in (run[0], run[-1]):
                        cv2.circle(overlay, point, radius, color, -1, cv2.LINE_AA)
                        cv2.circle(alpha_mask, point, radius, int(self.alpha * 255), -1, cv2.LINE_AA)

        return overlay, alpha_mask, dict(self.word_colors)
