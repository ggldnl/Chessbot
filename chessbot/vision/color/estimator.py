"""
Finds out which color the human plays, by looking at which one is set up on their side of the board. We do this before
each game.

The two sides have pieces of different colors (PIECE_COLORS) and the board is black and white, so a range of hue,
saturation and value for each color is enough to pick the pieces out. Hue is a circle that starts and ends at red: when a
color sits across that point, we take the hues outside its range instead of those inside (hue_wraps).

We do it on the top-down view. For each square we take how much of it is covered by white pieces minus how much is covered
by black ones, and the half of the board with more white is where the white pieces are. The human's half is the top four
rows of the view.

TODO remove this module as soon as YOLO is trained on the whole set: the pieces it finds already tell the colors
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX

# How we paint the pieces in draw_masks(), in BGR. White pieces are painted white and black ones black, whatever
# their real color is, and each is outlined with the other color
MASK_COLORS = {chess.WHITE: (255, 255, 255), chess.BLACK: (0, 0, 0)}


def color_mask(hsv, low, high, hue_wraps):
    # The pixels of an HSV image between low and high. With hue_wraps we want the hues outside the range instead
    (h0, s0, v0), (h1, s1, v1) = low, high
    mask = cv2.inRange(hsv, np.array((0, s0, v0), np.uint8), np.array((179, s1, v1), np.uint8))  # only saturation and value for now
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
        self.player_color = None  # the color on the human's side, None if we can't tell
        self.score = 0  # how much whiter the human's half is than the robot's, from -2 to 2
        self.cover = None  # for each square, the part covered by white pieces minus the one covered by black, laid out as the top-down view

    @property
    def opponent_color(self):
        return None if self.player_color is None else not self.player_color

    def masks(self, view):
        # For each color, the pixels of a top-down view where we see its pieces
        hsv = cv2.cvtColor(cv2.GaussianBlur(view, (5, 5), 0), cv2.COLOR_BGR2HSV)
        masks = {}
        for color, (low, high, hue_wraps) in self.ranges.items():
            mask = color_mask(hsv, low, high, hue_wraps)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # get rid of isolated pixels
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill small holes
            masks[color] = mask.astype(bool)
        return masks

    def estimate(self, frame):
        # The color on the human's side in a camera frame, or None if we can't tell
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
        # Paint the pieces we found on a copy of a top-down view, to check the color ranges
        masks = self.masks(view)
        tint = view.copy()
        for color, mask in masks.items():
            tint[mask] = MASK_COLORS[color]
        out = cv2.addWeighted(tint, 0.6, view, 0.4, 0)
        for color, mask in masks.items():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, MASK_COLORS[not color], 1)
        return out
