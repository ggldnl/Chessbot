"""
Change detection: compares two top-down images of the board square by square.

It is used for two things:
- motion: comparing consecutive frames tells if something is moving (a hand, a piece)
- changes: comparing with the last confirmed position tells which squares changed
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import square_crop


def square_changes(before, after):
    # How much each square changed between two top-down images, as {square: difference}
    a = cv2.GaussianBlur(before, (5, 5), 0)
    b = cv2.GaussianBlur(after, (5, 5), 0)
    diff = cv2.absdiff(a, b)
    changes = {sq: float(square_crop(diff, sq).mean()) for sq in chess.SQUARES}

    # Most squares do not change: their median is the noise level (light, auto exposure)
    noise = np.median(list(changes.values()))
    return {sq: max(v - noise, 0.0) for sq, v in changes.items()}


def changed_squares(changes):
    return {sq for sq, v in changes.items() if v > config.CHANGE_THRESHOLD}


def is_moving(previous, current):
    return max(square_changes(previous, current).values()) > config.MOTION_THRESHOLD
