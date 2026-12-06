"""
What the recognizer works on: one image per square, labelled with the piece on it.
Shared by data collection, training and the recognizer itself (no torch needed here).
"""

import chess
import cv2

from chessbot.vision.board import SQUARE_PX

CONTEXT_PX = SQUARE_PX // 2  # each image is the square plus half a square around it: tall pieces spill over
IMAGE_PX = SQUARE_PX + 2 * CONTEXT_PX


def label_of(piece):
    # "empty", "white_pawn", ..., "black_king"
    if piece is None:
        return "empty"
    color = "white" if piece.color == chess.WHITE else "black"
    return f"{color}_{chess.piece_name(piece.piece_type)}"


# All 13 labels, sorted like the dataset folders are
LABELS = sorted([label_of(None)] + [label_of(chess.Piece(t, c)) for c in chess.COLORS for t in chess.PIECE_TYPES])


def square_images(top_down):
    # {square: image of the square with some context around it}
    padded = cv2.copyMakeBorder(top_down, CONTEXT_PX, CONTEXT_PX, CONTEXT_PX, CONTEXT_PX, cv2.BORDER_CONSTANT)
    images = {}
    for sq in chess.SQUARES:
        x = chess.square_file(sq) * SQUARE_PX  # in the padded image the square starts at +CONTEXT_PX
        y = (7 - chess.square_rank(sq)) * SQUARE_PX
        images[sq] = padded[y:y + IMAGE_PX, x:x + IMAGE_PX]
    return images
