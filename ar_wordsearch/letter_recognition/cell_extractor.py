


def extract_cells(warped_grid, rows, columns, margin_ratio=0.12):
    """
    Extract individual letter cells from a warped grid.

    Parameters:
        warped_grid: Perspective-corrected grid image.
        rows: Number of grid rows.
        columns: Number of grid columns.
        margin_ratio: Percentage removed from each cell border.

    Returns:
        List of dictionaries containing cell information.
    """

    if warped_grid is None:
        raise ValueError("Warped grid is None!")

    if rows <= 0 or columns <= 0:
        raise ValueError("Rows and columns must be positive!")

    if not 0 <= margin_ratio < 0.5:
        raise ValueError("Invalid margin ratio!")

    height, width = warped_grid.shape[:2]

    cell_width = width / columns
    cell_height = height / rows

    cells = []

    for row in range(rows):

        for col in range(columns):

            # Calculate cell boundaries
            x1 = round(col * cell_width)
            x2 = round((col + 1) * cell_width)

            y1 = round(row * cell_height)
            y2 = round((row + 1) * cell_height)

            # Remove margins around the cell
            margin_x = round(cell_width * margin_ratio)
            margin_y = round(cell_height * margin_ratio)

            x1_crop = x1 + margin_x
            x2_crop = x2 - margin_x

            y1_crop = y1 + margin_y
            y2_crop = y2 - margin_y

            # Extract cell image
            cell_image = warped_grid[
                y1_crop:y2_crop,
                x1_crop:x2_crop
            ]

            if cell_image.size == 0:
                raise ValueError(
                    f"Empty cell at row={row}, col={col}"
                )

            cells.append({
                "row": row,
                "col": col,
                "image": cell_image,
                "bbox": (x1, y1, x2, y2)
            })

    return cells
