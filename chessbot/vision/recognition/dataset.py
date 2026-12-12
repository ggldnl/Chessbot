"""
Recognizer input: one image per square, labelled with its piece. No torch needed here.

Each image is cropped from the camera image along the piece axis given by the calibration, rotated so
the piece is upright and scaled to a fixed square size. See notebooks/upright_crops.ipynb.

Squares are named as in the top-down view, white on the human's side (see vision/board.py).
"""

import chess
import cv2
import numpy as np

from chessbot.vision.board import piece_height

# Sizes in squares, as seen at that point of the image
CROP_WIDTH = 1.2  # across the piece
CROP_BELOW = 0.5  # below the base
CROP_ABOVE = 2.2  # above the base, must fit the king

IMAGE_WIDTH = 80  # recognizer input width
IMAGE_HEIGHT = round(IMAGE_WIDTH * (CROP_BELOW + CROP_ABOVE) / CROP_WIDTH)


def label_of(piece):
    # "empty", "white_pawn", ..., "black_king"
    if piece is None:
        return "empty"
    color = "white" if piece.color == chess.WHITE else "black"
    return f"{color}_{chess.piece_name(piece.piece_type)}"


# All 13 labels, sorted as the dataset folders
LABELS = sorted([label_of(None)] + [label_of(chess.Piece(t, c)) for c in chess.COLORS for t in chess.PIECE_TYPES])


def king_length(calibration, square):
    # King length in the image, in squares
    base, top, size = calibration.piece_axis(square, piece_height(chess.KING))
    return np.linalg.norm(top - base) / size


def crop_transform(calibration, square):
    # Affine map from crop pixels to camera pixels
    base, top, size = calibration.piece_axis(square, piece_height(chess.KING))
    up = top - base
    length = np.linalg.norm(up)
    up = up / length if length > 1 else np.array([0.0, -1.0])  # any direction right under the camera
    across = np.array([-up[1], up[0]])  # right of the piece, not mirrored
    scale = size * CROP_WIDTH / IMAGE_WIDTH  # camera pixels per image pixel
    top_left = base + size * (CROP_ABOVE * up - CROP_WIDTH / 2 * across)
    return np.column_stack([scale * across, -scale * up, top_left])


def square_images(frame, calibration):
    # {square: upright crop}
    return {
        sq: cv2.warpAffine(frame, crop_transform(calibration, sq), (IMAGE_WIDTH, IMAGE_HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for sq in chess.SQUARES
    }
