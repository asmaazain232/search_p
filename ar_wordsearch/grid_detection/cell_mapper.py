
import numpy as np


def create_cell_map(warped, rows, cols, inverse_matrix):
    """
    Create a map containing information about every grid cell.

    Each cell contains:
    - row and column index
    - center in warped image coordinates
    - center in original image coordinates
    - eight neighboring cell coordinates
    """

    if warped is None:
        raise ValueError("Warped image is None!")

    if rows <= 0 or cols <= 0:
        raise ValueError("Rows and columns must be positive!")

    height, width = warped.shape[:2]

    cell_height = height / rows
    cell_width = width / cols

    cell_map = []

    for row in range(rows):
        for col in range(cols):

            # Center in warped image
            center_x = (col + 0.5) * cell_width
            center_y = (row + 0.5) * cell_height

            center_warped = np.array(
                [center_x, center_y],
                dtype=np.float32
            )

            # Convert center to original image coordinates
            point = np.array(
                [[[center_x, center_y]]],
                dtype=np.float32
            )

            center_original = np.array(
                [
                    np.squeeze(
                        cv2_perspective_transform(point, inverse_matrix)
                    )
                ]
            )[0]

            # Eight neighbors
            neighbors = {}

            directions = {
                "top": (-1, 0),
                "bottom": (1, 0),
                "left": (0, -1),
                "right": (0, 1),
                "top_left": (-1, -1),
                "top_right": (-1, 1),
                "bottom_left": (1, -1),
                "bottom_right": (1, 1)
            }

            for direction, (dr, dc) in directions.items():

                neighbor_row = row + dr
                neighbor_col = col + dc

                if (
                    0 <= neighbor_row < rows
                    and 0 <= neighbor_col < cols
                ):
                    neighbors[direction] = (
                        neighbor_row,
                        neighbor_col
                    )
                else:
                    neighbors[direction] = None

            cell_info = {
                "row": row,
                "col": col,
                "center_warped": center_warped,
                "center_original": center_original,
                "neighbors": neighbors
            }

            cell_map.append(cell_info)

    return cell_map


def cv2_perspective_transform(point, matrix):
    """
    Transform a point using an inverse perspective matrix.
    """
    import cv2

    return cv2.perspectiveTransform(point, matrix)
