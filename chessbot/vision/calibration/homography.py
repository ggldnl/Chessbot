"""
Finds the board in a camera image and the homography to the top-down view (see vision/board.py).
"""

import chess
import cv2
import numpy as np

from chessbot.vision.board import BOARD_PX, ROT90, ROT180, SQUARE_PX, square_crop, warp


def find_corners(gray):
    # The 7 x 7 inner corners, None if not found. Tries both detectors at a few sizes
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
    # Homography to the top-down view, None if the board is not found. Use the empty board
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = find_corners(gray)
    if corners is None:
        return None
    corners = corners.reshape(7, 7, 2)

    # Corners can come transposed, which mirrors the board
    a = corners[0, 1] - corners[0, 0]
    b = corners[1, 0] - corners[0, 0]
    if a[0] * b[1] - a[1] * b[0] < 0:
        corners = corners.transpose(1, 0, 2)

    ideal = np.array([[(c + 1) * SQUARE_PX, (r + 1) * SQUARE_PX] for r in range(7) for c in range(7)], np.float32)
    H, _ = cv2.findHomography(corners.reshape(-1, 2), ideal)

    # a1 must be dark, otherwise the view is rotated by 90 degrees
    top_down = warp(gray, H)
    dark = sum(square_crop(top_down, sq).mean() for sq in chess.SQUARES if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 0)
    light = sum(square_crop(top_down, sq).mean() for sq in chess.SQUARES if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1)
    if dark > light:
        H = ROT90 @ H

    # Keep the camera orientation: the bottom of the view must be lower in the image than the top
    G = np.linalg.inv(H)
    top, bottom = cv2.perspectiveTransform(np.array([[[BOARD_PX / 2, 0], [BOARD_PX / 2, BOARD_PX]]], np.float64), G)[0]
    if bottom[1] < top[1]:
        H = ROT180 @ H

    return H

