# Labelled panels shared by the README backend figures.
import paz

from style import INK, BORDER, to_uint8


def compute_panel_shape(H, W, grid):
    num_rows, num_columns = grid
    panel_H = (H - (num_rows - 1) * BORDER) // num_rows
    panel_W = (W - (num_columns - 1) * BORDER) // num_columns
    return panel_H, panel_W


def label(image, message):
    H, W = image.shape[:2]
    band = (0, H - 20), (W, H), to_uint8(INK), -1
    image = paz.draw.rectangle(paz.to_numpy(image).copy(), *band)
    return paz.draw.text(image, message, (5, H - 6), 0.5, (255, 255, 255), 1)
