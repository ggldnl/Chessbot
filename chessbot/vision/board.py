"""
Board geometry: the top-down view of the board, which the calibration's homography gives.

In the top-down view every square is SQUARE_PX x SQUARE_PX, seen from the white side:
a8 is top-left, h1 is bottom-right.
"""

import chess
import cv2
import numpy as np

SQUARE_PX = 64
BOARD_PX = 8 * SQUARE_PX

# Rotations of the top-down view, applied on top of a homography
ROT90 = np.array([[0, 1, 0], [-1, 0, BOARD_PX], [0, 0, 1]], np.float64)
ROT180 = np.array([[-1, 0, BOARD_PX], [0, -1, BOARD_PX], [0, 0, 1]], np.float64)


def square_origin(square):
    # Top-left corner of a square in the top-down view
    return chess.square_file(square) * SQUARE_PX, (7 - chess.square_rank(square)) * SQUARE_PX


def square_crop(top_down, square, margin=0.2):
    """
    Central part of a square in the top-down view, the margin keeps out the neighbours
    """
    
    x, y = square_origin(square)
    m = int(margin * SQUARE_PX)
    return top_down[y + m:y + SQUARE_PX - m, x + m:x + SQUARE_PX - m]


def warp(image, H):
    return cv2.warpPerspective(image, H, (BOARD_PX, BOARD_PX))


def warp_whole(image, H, reach=2):
    """
    The whole image seen from above, not only the board, no larger than the image itself. Returns the view
    and the matrix from top-down view coordinates to its pixels. It goes at most reach board sides past
    the board: when the camera sees the horizon the view would never end
    """

    h, w = image.shape[:2]
    # The border of the image in the top-down view, without the points beyond the horizon
    t = np.linspace(0, 1, 50)[:, None]
    border = np.concatenate([np.hstack([t * w, 0 * t]), np.hstack([w + 0 * t, t * h]), np.hstack([t * w, h + 0 * t]), np.hstack([0 * t, t * h])])
    points = np.hstack([border, np.ones((len(border), 1))]) @ H.T
    points = points[points[:, 2] > 1e-9]
    points = points[:, :2] / points[:, 2:]

    lo, hi = -reach * BOARD_PX, (1 + reach) * BOARD_PX
    x0, y0 = np.clip(points.min(axis=0), lo, hi)
    x1, y1 = np.clip(points.max(axis=0), lo, hi)
    scale = min(1, max(h, w) / max(x1 - x0, y1 - y0))
    M = np.array([[scale, 0, -scale * x0], [0, scale, -scale * y0], [0, 0, 1]], np.float64)
    size = (int(np.ceil(scale * (x1 - x0))), int(np.ceil(scale * (y1 - y0))))
    return cv2.warpPerspective(image, M @ H, size), M


def draw_squares(top_down, M=np.eye(3)):
    """
    Grid and square names on a copy of the top-down view. M, a scale and a shift, takes the top-down
    view coordinates to the image's pixels, as warp_whole() gives it
    """

    out = top_down.copy()
    scale = M[0, 0]
    for square in chess.SQUARES:
        x, y = square_origin(square)
        corners = np.array([[x, y, 1], [x + SQUARE_PX, y + SQUARE_PX, 1]], np.float64) @ M.T
        (x0, y0), (x1, y1) = np.round(corners[:, :2]).astype(int)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), 1)
        cv2.putText(out, chess.square_name(square), (x0 + round(4 * scale), y0 + round(18 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 255), 1)
    return out
