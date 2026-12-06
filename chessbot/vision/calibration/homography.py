"""
Finds the board in a camera image: the homography from the camera image to the top-down view
(see vision/board.py), saved by the calibration and loaded by every tool that looks at the board.
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import ROT90, SQUARE_PX, square_crop, warp


def find_corners(gray):
    # The 7 x 7 inner corners of the board, None if not found.
    # Two detectors, each tried at a few image sizes: the SB one is more robust, but a dark frame
    # around the board confuses it; the classic one sometimes only works on a smaller image
    for scale in (1.0, 0.75, 0.5):
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found, corners = cv2.findChessboardCornersSB(small, (7, 7))
        if not found:
            found, corners = cv2.findChessboardCorners(small, (7, 7))
        if found:
            corners = (corners / scale).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return None


def find_homography(image):
    # Homography from the camera image to the top-down view, None if the board is not found.
    # Works best on the empty board: pieces can hide the corners between the squares
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = find_corners(gray)
    if corners is None:
        return None
    corners = corners.reshape(7, 7, 2)

    # The 7 x 7 inner corners can come in transposed order, which would give a mirrored board: moving along a row and then along a column must turn the same way as in the top-down view
    a = corners[0, 1] - corners[0, 0]
    b = corners[1, 0] - corners[0, 0]
    if a[0] * b[1] - a[1] * b[0] < 0:
        corners = corners.transpose(1, 0, 2)

    ideal = np.array([[(c + 1) * SQUARE_PX, (r + 1) * SQUARE_PX] for r in range(7) for c in range(7)], np.float32)
    H, _ = cv2.findHomography(corners.reshape(-1, 2), ideal)

    # a1 and the squares of the same color are dark: if they come out light, the view is rotated by 90 degrees. All 64 squares are compared so that pieces on some of them do not matter
    top_down = warp(gray, H)
    dark = sum(square_crop(top_down, sq).mean() for sq in chess.SQUARES if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 0)
    light = sum(square_crop(top_down, sq).mean() for sq in chess.SQUARES if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1)
    if dark > light:
        H = ROT90 @ H
    
    return H


def save_calibration(H):
    np.savez(config.CALIBRATION_FILE, H=H)


def load_calibration():
    if not config.CALIBRATION_FILE.exists():
        raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
    return np.load(config.CALIBRATION_FILE)["H"]
