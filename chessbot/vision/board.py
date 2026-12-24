"""
Where things are on the board, and what the pieces are called.

Positions on the board are in metres, from its centre: x goes from file a to h, y from rank 1 to 8, and z points up. The
arm uses the same frame.

The calibration can't tell the two sides of the board apart, so it always names the squares as if white were on the
human's side. When black is there instead, game_square() gives the right names.

The top-down view is oriented like the camera image, with the robot's side at the bottom and the human's at the top. This
puts a1 at the top right. Each square is SQUARE_PX wide.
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
    # The other way around: from a label to a python-chess piece, None for "empty"
    if label == "empty":
        return None
    color, name = label.split("_")
    return chess.Piece(chess.PIECE_NAMES.index(name), chess.COLOR_NAMES.index(color))


# All 13 labels: empty comes first, then the white pieces from pawn to king, then the black ones
LABELS = [label_of(None)] + [label_of(chess.Piece(t, c)) for c in (chess.WHITE, chess.BLACK) for t in chess.PIECE_TYPES]


def square_center(square):
    # Where the centre of a square is on the board, as (x, y) in metres
    return (chess.square_file(square) - 3.5) * config.SQUARE_SIZE, (chess.square_rank(square) - 3.5) * config.SQUARE_SIZE


def square_origin(square):
    # Where the top-left corner of a square is in the top-down view, in pixels
    return (7 - chess.square_file(square)) * SQUARE_PX, chess.square_rank(square) * SQUARE_PX


def view_to_board(u, v):
    # From pixels of the top-down view to (x, y) on the board, in metres
    return (4 - np.asarray(u) / SQUARE_PX) * config.SQUARE_SIZE, (np.asarray(v) / SQUARE_PX - 4) * config.SQUARE_SIZE


def game_square(square, human_side):
    # From the name a square has in the calibration to the one it has in the game. With black on the human's side the
    # board is turned around, so a1 becomes h8
    return square if human_side == chess.WHITE else 63 - square


def draw_squares(view):
    # Draw the grid and the names of the squares on a copy of the top-down view
    out = view.copy()
    for square in chess.SQUARES:
        x, y = square_origin(square)
        name = chess.square_name(square)
        cv2.rectangle(out, (x, y), (x + SQUARE_PX, y + SQUARE_PX), (0, 0, 255), 1)
        cv2.putText(out, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
