"""
Footprints: where each piece should appear in the camera image, from the camera model and the piece heights.

A piece is modelled as a vertical cylinder, its footprint is the outline of its base and top circles.
"""

import chess
import cv2
import numpy as np

from chessbot.vision.board import SQUARE_PX, game_square, piece_height, square_origin

RADIUS = 0.35  # piece radius, in squares
POINTS = 16  # points on each circle

WHITE_COLOR = (255, 255, 0)  # BGR
BLACK_COLOR = (255, 0, 255)


def outline(calibration, square, piece_type):
    # Image polygon of a piece on a top-down square, in camera pixels
    x0, y0 = square_origin(square)
    angles = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
    x = x0 + SQUARE_PX / 2 + RADIUS * SQUARE_PX * np.cos(angles)
    y = y0 + SQUARE_PX / 2 + RADIUS * SQUARE_PX * np.sin(angles)
    base = np.column_stack([x, y, np.zeros(POINTS)])
    top = np.column_stack([x, y, np.full(POINTS, piece_height(piece_type) * SQUARE_PX)])
    pixels = calibration.project(np.vstack([base, top])).astype(np.float32)
    return cv2.convexHull(pixels).reshape(-1, 2)


class Footprints:

    def __init__(self, calibration):
        # {(top-down square, piece type): polygon}
        self.outlines = {(sq, t): outline(calibration, sq, t).round().astype(np.int32) for sq in chess.SQUARES for t in chess.PIECE_TYPES}

    def draw(self, frame, board, human_side=chess.WHITE):
        # Footprints of the pieces of board on a copy of the camera frame
        pieces = [(self.outlines[game_square(sq, human_side), piece.piece_type], piece) for sq, piece in board.piece_map().items()]
        pieces.sort(key=lambda item: item[0][:, 1].max())  # far pieces first, near ones on top
        fill = frame.copy()
        for polygon, piece in pieces:
            cv2.fillPoly(fill, [polygon], WHITE_COLOR if piece.color == chess.WHITE else BLACK_COLOR)
        out = cv2.addWeighted(fill, 0.25, frame, 0.75, 0)
        for polygon, piece in pieces:
            cv2.polylines(out, [polygon], True, WHITE_COLOR if piece.color == chess.WHITE else BLACK_COLOR, 2)
            x, y = polygon[:, 0].mean(), polygon[:, 1].max()  # near the base
            cv2.putText(out, piece.symbol(), (int(x) - 5, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        return out
