"""
Which color the human plays: the one set up on their side of the board, read before each game.

Each side has pieces of its own color (PIECE_COLORS), on a black and white board: a range of hue, saturation
and value per piece color separates the pieces from the board, whatever their real color. Hue is a circle cut
at red: for a color across the cut, the hues outside the range are taken instead of those inside it (hue_wraps).

The masks are taken on the top-down view, where each square gets the share of it covered by white pieces minus
the share covered by black ones: the half with more white holds the white pieces. The top four rows of the
view are the human's half.

TODO remove this module as soon as YOLO is trained on the whole set: the pieces it finds already tell the colors
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX

# BGR, mask tint of the white and black pieces whatever their real color, each outlined in the other one
MASK_COLORS = {chess.WHITE: (255, 255, 255), chess.BLACK: (0, 0, 0)}


def color_mask(hsv, low, high, hue_wraps):
    # Pixels of an HSV image inside the range (low, high). With hue_wraps, the hue outside low..high is taken instead
    (h0, s0, v0), (h1, s1, v1) = low, high
    mask = cv2.inRange(hsv, np.array((0, s0, v0), np.uint8), np.array((179, s1, v1), np.uint8))  # saturation and value
    hue = cv2.inRange(hsv[..., 0], h0, h1)
    if hue_wraps:
        hue = cv2.bitwise_not(hue)
    return cv2.bitwise_and(mask, hue)


class ColorEstimator:

    def __init__(self, calibration):
        self.calibration = calibration
        self.ranges = {}  # {color: (low, high, hue_wraps)}
        for color in chess.COLORS:
            c = config.PIECE_COLORS[chess.COLOR_NAMES[color]]
            self.ranges[color] = (c["low"], c["high"], c["hue_wraps"])
        self.player_color = None  # color on the human's side, None while unclear
        self.score = 0  # human's half cover minus robot's half, -2 to 2
        self.cover = None  # 8x8 share of each square covered by white minus black pieces, laid out as the top-down view

    @property
    def opponent_color(self):
        return None if self.player_color is None else not self.player_color

    def masks(self, view):
        # {color: pixels with the color of its pieces}, of a top-down view
        hsv = cv2.cvtColor(cv2.GaussianBlur(view, (5, 5), 0), cv2.COLOR_BGR2HSV)
        masks = {}
        for color, (low, high, hue_wraps) in self.ranges.items():
            mask = color_mask(hsv, low, high, hue_wraps)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop isolated pixels
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill small holes
            masks[color] = mask.astype(bool)
        return masks

    def estimate(self, frame):
        # The color on the human's side in a camera frame, None if unclear
        masks = self.masks(self.calibration.top_down(frame))
        cover = {color: mask.reshape(8, SQUARE_PX, 8, SQUARE_PX).mean(axis=(1, 3)) for color, mask in masks.items()}
        squares = cover[chess.WHITE] - cover[chess.BLACK]
        self.score = float(squares[:4].mean() - squares[4:].mean())
        self.cover = squares.round(2).tolist()
        self.player_color = None
        if abs(self.score) > config.SIDES_THRESHOLD:
            self.player_color = chess.WHITE if self.score > 0 else chess.BLACK
        return self.player_color

    def draw_masks(self, view):
        # The piece masks on a copy of a top-down view, white pieces in white, black ones in black
        masks = self.masks(view)
        tint = view.copy()
        for color, mask in masks.items():
            tint[mask] = MASK_COLORS[color]
        out = cv2.addWeighted(tint, 0.6, view, 0.4, 0)
        for color, mask in masks.items():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, MASK_COLORS[not color], 1)
        return out
