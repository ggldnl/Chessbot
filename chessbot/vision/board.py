"""
Board geometry in the top-down view given by the calibration homography.

The view keeps the camera orientation: robot's side at the bottom, human's side at the top.
Squares are SQUARE_PX wide and named as if white were on the human's side (a1 top-right, h8 bottom-left).
Use game_square() to get the names when black is on the human's side.
"""

import chess
import cv2
import numpy as np

from chessbot import config

SQUARE_PX = 64
BOARD_PX = 8 * SQUARE_PX

# Rotations of the top-down view, to apply on a homography
ROT90 = np.array([[0, 1, 0], [-1, 0, BOARD_PX], [0, 0, 1]], np.float64)
ROT180 = np.array([[-1, 0, BOARD_PX], [0, -1, BOARD_PX], [0, 0, 1]], np.float64)


def square_origin(square):
    # Top-left corner of a square in the top-down view
    return (7 - chess.square_file(square)) * SQUARE_PX, chess.square_rank(square) * SQUARE_PX


def piece_height(piece_type):
    # Height of a piece in squares
    return config.PIECES[chess.piece_name(piece_type)]["height"] / config.SQUARE_SIZE


def game_square(square, human_side):
    # Game square of a top-down square, with black on the human's side a1 is where h8 is
    return square if human_side == chess.WHITE else 63 - square


def square_crop(top_down, square, margin=0.2):
    """
    Center of a square in the top-down view, without the margin
    """
    
    x, y = square_origin(square)
    m = int(margin * SQUARE_PX)
    return top_down[y + m:y + SQUARE_PX - m, x + m:x + SQUARE_PX - m]


def warp(image, H):
    return cv2.warpPerspective(image, H, (BOARD_PX, BOARD_PX))


def warp_wide(image, H):
    """
    Top-down view with the image aspect ratio, showing what is around the board too.
    Returns the view and the board x offset in pixels
    """

    h, w = image.shape[:2]
    width = max(BOARD_PX, round(BOARD_PX * w / h))
    shift = (width - BOARD_PX) // 2
    T = np.array([[1, 0, shift], [0, 1, 0], [0, 0, 1]], np.float64)
    return cv2.warpPerspective(image, T @ H, (width, BOARD_PX)), shift


def draw_squares(top_down, shift=0, human_side=chess.WHITE):
    """
    Draw grid and square names on a copy of the top-down view.
    shift: board x offset from warp_wide(), human_side: color on the human's side, for the names
    """

    out = top_down.copy()
    for square in chess.SQUARES:
        x, y = square_origin(square)
        x += shift
        name = chess.square_name(game_square(square, human_side))
        cv2.rectangle(out, (x, y), (x + SQUARE_PX, y + SQUARE_PX), (0, 0, 255), 1)
        cv2.putText(out, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
