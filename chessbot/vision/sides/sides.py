"""
Sides: which color is on the human's side, before a game.

It reads the detection masks, so it works with pieces of any color (PIECE_COLORS sets which pixels are
white pieces and which are black ones). Laid on the top-down view, each square gets the share of it covered
by white pieces minus the share covered by black ones: the half with more white holds the white pieces.
In the top-down view the top four rows are the human's half.
"""

from dataclasses import dataclass

import chess
import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX, warp


@dataclass
class Sides:
    human: chess.Color = None  # color on the human's side, None if unclear
    score: float = 0  # human's half cover minus robot's half, -2 to 2
    cover: list = None  # 8x8 share of each square covered by white minus black pieces, laid out as the top-down view


class SideReader:

    def __init__(self, H):
        # H: homography from the frames the masks come from to the top-down view
        self.H = H

    def cover(self, mask):
        # Share of each top-down square covered by a mask, 8x8
        top_down = warp(mask.astype(np.float32), self.H)
        return top_down.reshape(8, SQUARE_PX, 8, SQUARE_PX).mean(axis=(1, 3))

    def read(self, masks):
        # masks: {color: mask of its pieces}, from the detector
        squares = self.cover(masks[chess.WHITE]) - self.cover(masks[chess.BLACK])
        score = float(squares[:4].mean() - squares[4:].mean())

        human = None
        if abs(score) > config.SIDES_THRESHOLD:
            human = chess.WHITE if score > 0 else chess.BLACK
        return Sides(human, score, squares.round(2).tolist())
