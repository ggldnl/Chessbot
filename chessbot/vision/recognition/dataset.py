"""
What the recognizer works on: one image per square, labelled with the piece on it.
Shared by data collection, training and the recognizer itself (no torch needed here).

Each image is cut from the camera image along the piece standing on the square: the calibration tells
where the middle of the square is (the base of the piece) and where the top of a king standing there
appears. The crop is laid along that line and turned so that the piece stands upright with its base
near the bottom centre, and scaled so that a square always has the same size. So every square, near
the camera or far from it, gives the same kind of picture: a piece standing upright, seen from some angle.
The study behind these choices is in notebooks/upright_crops.ipynb.

The images are named after the squares of the calibration, made with white on the human's side.
"""

import chess
import cv2
import numpy as np

from chessbot import config

# Sizes in squares, as large as a square appears at that spot of the image
CROP_WIDTH = 1.2  # across the piece: it can lean over the neighbours
CROP_BELOW = 0.5  # below the base of the piece
CROP_ABOVE = 2.2  # above it: room for the king, the calibration warns if it does not fit

IMAGE_WIDTH = 80  # pixels of the recognizer's input
IMAGE_HEIGHT = round(IMAGE_WIDTH * (CROP_BELOW + CROP_ABOVE) / CROP_WIDTH)


def label_of(piece):
    # "empty", "white_pawn", ..., "black_king"
    if piece is None:
        return "empty"
    color = "white" if piece.color == chess.WHITE else "black"
    return f"{color}_{chess.piece_name(piece.piece_type)}"


# All 13 labels, sorted like the dataset folders are
LABELS = sorted([label_of(None)] + [label_of(chess.Piece(t, c)) for c in chess.COLORS for t in chess.PIECE_TYPES])


def king_length(calibration, square):
    # How long a king standing on square appears in the image, in squares
    base, top, size = calibration.piece_axis(square, config.KING_HEIGHT)
    return np.linalg.norm(top - base) / size


def crop_transform(calibration, square):
    # Affine map from the pixels of the square's image to camera pixels
    base, top, size = calibration.piece_axis(square, config.KING_HEIGHT)
    up = top - base
    length = np.linalg.norm(up)
    up = up / length if length > 1 else np.array([0.0, -1.0])  # right under the camera a piece is seen from above, any direction works
    across = np.array([-up[1], up[0]])  # to the right of the piece, so the image is not mirrored
    scale = size * CROP_WIDTH / IMAGE_WIDTH  # camera pixels per image pixel
    top_left = base + size * (CROP_ABOVE * up - CROP_WIDTH / 2 * across)
    return np.column_stack([scale * across, -scale * up, top_left])


def square_images(frame, calibration):
    # {square: upright image of the piece standing on it}, from the camera image
    return {
        sq: cv2.warpAffine(frame, crop_transform(calibration, sq), (IMAGE_WIDTH, IMAGE_HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for sq in chess.SQUARES
    }
