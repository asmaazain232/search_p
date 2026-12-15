
import numpy as np

from grid_detection.cell_mapper import create_cell_map

# Create a sample warped grid
warped = np.zeros((700, 700, 3), dtype=np.uint8)

# Identity matrix for this test
inverse_matrix = np.eye(3, dtype=np.float32)

rows = 10
cols = 10

cell_map = create_cell_map(
    warped,
    rows,
    cols,
    inverse_matrix
)

# Test number of cells
print("Number of cells:", len(cell_map))
assert len(cell_map) == 100

# Test first cell
first_cell = cell_map[0]

print("\nFirst Cell:")
print("Row:", first_cell["row"])
print("Column:", first_cell["col"])
print("Warped Center:", first_cell["center_warped"])
print("Original Center:", first_cell["center_original"])
print("Neighbors:", first_cell["neighbors"])

assert first_cell["row"] == 0
assert first_cell["col"] == 0

# Top-left cell should have 3 valid neighbors
valid_neighbors = [
    value
    for value in first_cell["neighbors"].values()
    if value is not None
]

assert len(valid_neighbors) == 3

# Test center cell
center_cell = cell_map[55]

valid_neighbors = [
    value
    for value in center_cell["neighbors"].values()
    if value is not None
]

assert len(valid_neighbors) == 8

print("\nCell Mapper Test Passed!")
