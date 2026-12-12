"""
Sides: which color is on the human's side, before a game.

White pieces make dark squares brighter, black pieces make light squares darker. Compared with the empty
board, the half that got brighter has the white pieces. Comparing the halves cancels light and exposure.
In the top-down view the top four rows are the human's half.
"""

from dataclasses import dataclass

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX, warp


@dataclass
class Sides:
    human: chess.Color = None  # color on the human's side, None if unclear
    score: float = 0  # human's half brightening minus robot's half, gray levels
    brightening: list = None  # 8x8 brightening from the empty board, laid out as the top-down view


class SideReader:

    def __init__(self, calibration, empty_board=config.CALIBRATION_FRAME):
        self.H = calibration.H
        empty = cv2.imread(str(empty_board))
        if empty is None:
            raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
        self.empty = self.gray_top_down(empty)

    def gray_top_down(self, frame):
        # Blurred gray top-down view
        gray = cv2.cvtColor(warp(frame, self.H), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    def read(self, frame):
        diff = self.gray_top_down(frame) - self.empty
        squares = diff.reshape(8, SQUARE_PX, 8, SQUARE_PX).mean(axis=(1, 3))  # one value per square
        squares -= np.median(squares[2:6])  # the empty middle gives the light change
        score = float(squares[:4].mean() - squares[4:].mean())

        human = None
        if abs(score) > config.SIDES_THRESHOLD:
            human = chess.WHITE if score > 0 else chess.BLACK
        return Sides(human, score, squares.round(1).tolist())
