"""
Board geometry: the top-down view of the board, which the calibration's homography gives.

In the top-down view every square is SQUARE_PX x SQUARE_PX, seen from the white side:
a8 is top-left, h1 is bottom-right.
"""

import chess
import cv2
import numpy as np

SQUARE_PX = 64
BOARD_PX = 8 * SQUARE_PX

# Rotations of the top-down view, applied on top of a homography
ROT90 = np.array([[0, 1, 0], [-1, 0, BOARD_PX], [0, 0, 1]], np.float64)
ROT180 = np.array([[-1, 0, BOARD_PX], [0, -1, BOARD_PX], [0, 0, 1]], np.float64)


def square_origin(square):
    # Top-left corner of a square in the top-down view
    return chess.square_file(square) * SQUARE_PX, (7 - chess.square_rank(square)) * SQUARE_PX


def square_crop(top_down, square, margin=0.2):
    """
    Central part of a square in the top-down view, the margin keeps out the neighbours
    """
    
    x, y = square_origin(square)
    m = int(margin * SQUARE_PX)
    return top_down[y + m:y + SQUARE_PX - m, x + m:x + SQUARE_PX - m]


def warp(image, H):
    return cv2.warpPerspective(image, H, (BOARD_PX, BOARD_PX))


def warp_wide(image, H):
    """
    The board seen from above, as tall as the view, with what the image shows on its sides: the view has the
    aspect ratio of the image. Returns the view and how far right the board is in it, in pixels
    """

    h, w = image.shape[:2]
    width = max(BOARD_PX, round(BOARD_PX * w / h))
    shift = (width - BOARD_PX) // 2
    T = np.array([[1, 0, shift], [0, 1, 0], [0, 0, 1]], np.float64)
    return cv2.warpPerspective(image, T @ H, (width, BOARD_PX)), shift


def draw_squares(top_down, shift=0, bottom=chess.WHITE):
    """
    Grid and square names on a copy of the top-down view of the calibration (the human's side at the bottom),
    with the board shift pixels to the right as warp_wide() gives it.
    bottom: the color on the human's side, the names are those of the game played from there
    """

    out = top_down.copy()
    for square in chess.SQUARES:
        x, y = square_origin(square)
        x += shift
        name = chess.square_name(square if bottom == chess.WHITE else 63 - square)  # with black at the bottom, a1 is where h8 is
        cv2.rectangle(out, (x, y), (x + SQUARE_PX, y + SQUARE_PX), (0, 0, 255), 1)
        cv2.putText(out, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
