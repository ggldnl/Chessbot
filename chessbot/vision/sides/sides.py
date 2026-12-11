"""
Sides: which color stands on the human's side of the board, and so which one on the robot's side.

Before a game the white pieces fill one half of the board and the black pieces the other. Seen from above,
a white piece makes the board brighter where it stands on a dark square, a black piece makes it darker where
it stands on a light square, and a piece on a square of its own color changes little. Each half has as many
light squares as dark ones, so the half that turned brighter than the empty board (the frame saved by the
calibration) holds the white pieces. Comparing the two halves with each other keeps out whatever changes
the whole board at once: the light of the room, the exposure of the camera.

It only makes sense on a board set up for a new game: during the game the pieces mix.
The halves are those of the calibration, made with a1-h1 on the human's side: ranks 1-4 are the human's half.
"""

from dataclasses import dataclass

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX, warp


@dataclass
class Sides:
    human: chess.Color = None  # the color on the human's side, None if the halves are too alike to tell
    score: float = 0  # how much more the human's half brightened than the robot's half, gray levels
    brightening: list = None  # per square, gray levels brighter than the empty board (negative: darker), 8 rows from the robot's side to the human's side


class SideReader:

    def __init__(self, calibration, empty_board=config.CALIBRATION_FRAME):
        self.H = calibration.H
        empty = cv2.imread(str(empty_board))
        if empty is None:
            raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
        self.empty = self.gray_top_down(empty)

    def gray_top_down(self, frame):
        # The top-down view in gray levels, the human's side at the bottom
        gray = cv2.cvtColor(warp(frame, self.H), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    def read(self, frame):
        diff = self.gray_top_down(frame) - self.empty
        squares = diff.reshape(8, SQUARE_PX, 8, SQUARE_PX).mean(axis=(1, 3))  # one value per square, the robot's side in the first row
        squares -= np.median(squares[2:6])  # the middle of the board is empty before a game: its change is the light's
        score = float(squares[4:].mean() - squares[:4].mean())

        human = None
        if abs(score) > config.SIDES_THRESHOLD:
            human = chess.WHITE if score > 0 else chess.BLACK
        return Sides(human, score, squares.round(1).tolist())
