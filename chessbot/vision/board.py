"""
Board geometry and piece labels.

The board frame has its origin at the centre of the board, x from file a to h, y from rank 1 to 8, z up, in
metres: the arm uses the same one. Squares are named as if white were on the human's side, since the
calibration cannot tell the two sides apart. Use game_square() to get the names when black is on the human's side.

The top-down view keeps the camera orientation: robot's side at the bottom, human's side at the top, so a1 is
at the top right. Its squares are SQUARE_PX wide.
"""

import chess
import cv2
import numpy as np

from chessbot import config

SQUARE_PX = 64
BOARD_PX = 8 * SQUARE_PX


def label_of(piece):
    # "empty", "white_pawn", ..., "black_king"
    if piece is None:
        return "empty"
    return f"{chess.COLOR_NAMES[piece.color]}_{chess.piece_name(piece.piece_type)}"


def piece_of(label):
    # The python-chess piece of a label, None for "empty"
    if label == "empty":
        return None
    color, name = label.split("_")
    return chess.Piece(chess.PIECE_NAMES.index(name), chess.COLOR_NAMES.index(color))


# All 13 labels: empty, then the white pieces and the black ones from pawn to king
LABELS = [label_of(None)] + [label_of(chess.Piece(t, c)) for c in (chess.WHITE, chess.BLACK) for t in chess.PIECE_TYPES]


def square_center(square):
    # Centre of a square in the board frame, (x, y) in metres
    return (chess.square_file(square) - 3.5) * config.SQUARE_SIZE, (chess.square_rank(square) - 3.5) * config.SQUARE_SIZE


def square_origin(square):
    # Top-left corner of a square in the top-down view
    return (7 - chess.square_file(square)) * SQUARE_PX, chess.square_rank(square) * SQUARE_PX


def view_to_board(u, v):
    # Top-down view pixels to the board frame (x, y), in metres
    return (4 - np.asarray(u) / SQUARE_PX) * config.SQUARE_SIZE, (np.asarray(v) / SQUARE_PX - 4) * config.SQUARE_SIZE


def game_square(square, human_side):
    # Game square of a calibration square, with black on the human's side a1 is where h8 is
    return square if human_side == chess.WHITE else 63 - square


def draw_squares(view, margin=0, human_side=chess.WHITE):
    """
    Draw grid and square names on a copy of the top-down view.
    margin: pixels of the view around the board, human_side: color on the human's side, for the names
    """

    out = view.copy()
    for square in chess.SQUARES:
        x, y = square_origin(square)
        x, y = x + margin, y + margin
        name = chess.square_name(game_square(square, human_side))
        cv2.rectangle(out, (x, y), (x + SQUARE_PX, y + SQUARE_PX), (0, 0, 255), 1)
        cv2.putText(out, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
