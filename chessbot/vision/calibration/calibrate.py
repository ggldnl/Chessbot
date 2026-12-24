"""
Calibrates the top camera on the empty board. It's used by the Board tab of the dashboard (see calibration.py for what
a calibration is).

OpenCV finds the 7 x 7 corners where four squares meet, then cv2.calibrateCamera finds the camera that would see them
there. We only have one picture, so we keep the model simple: we look for the focal length and one coefficient of radial
distortion, and assume the optical centre is in the middle of the image. The focal length can only be measured if the
camera sees the board at an angle. If yours looks almost straight down, set CAMERA_FOCAL_PX in config.py.

The board looks the same from both sides, so we name the squares as if white were on the human's side: rank 1 is the row
at the top of the image. a1 must be a dark square.

Look at the preview before saving. On the left, the lines must fall on the lines between the squares, including the outer
ones. On the right, the board must look straight from above, with the robot's side at the bottom and a1-h1 at the top.
Whenever the camera or the board move, calibrate again.
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import draw_squares, square_center
from chessbot.vision.calibration.calibration import Calibration


def find_corners(gray):
    # Find the 7 x 7 inner corners, as a (7, 7, 2) array in pixels, or None if we can't. OpenCV has two detectors and each
    # can miss the board at some sizes, so we try both at a few of them
    for scale in (1.0, 0.75, 0.5):
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found, corners = cv2.findChessboardCornersSB(small, (7, 7))
        if not found:
            found, corners = cv2.findChessboardCorners(small, (7, 7))
        if found:
            corners = (corners / scale).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria).reshape(7, 7, 2)
    return None


def orient(grid):
    """
    OpenCV can start counting the corners from any side. Here we turn the grid so that grid[rank, file] is the corner
    between that rank and file and the next ones.
    There are 8 ways to turn or mirror it. We drop the mirrored ones by checking which way a1 -> h1 -> h8 turns, and of
    the others we keep the one with rank 1 at the top of the image
    """

    best = None
    for k in range(4):
        for flip in (False, True):
            g = np.rot90(grid, k)
            g = g.transpose(1, 0, 2) if flip else g
            along_files, along_ranks = g[0, 6] - g[0, 0], g[6, 6] - g[0, 6]
            if along_files[0] * along_ranks[1] - along_files[1] * along_ranks[0] >= 0:
                continue
            score = g[6, :, 1].mean() - g[0, :, 1].mean()  # highest when rank 1 is at the top
            if best is None or score > best[0]:
                best = (score, g)
    return best[1]


def calibrate(frame, focal=config.CAMERA_FOCAL_PX):
    # Returns the calibration and its reprojection error in pixels, or None for both if we can't find the board. If focal
    # is None we measure it, otherwise we trust the value given, in pixels
    grid = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if grid is None:
        return None, None
    grid = orient(grid)

    height, width = frame.shape[:2]
    board = np.array([[(f - 3) * config.SQUARE_SIZE, (r - 3) * config.SQUARE_SIZE, 0] for r in range(7) for f in range(7)], np.float32)
    image = grid.reshape(-1, 1, 2).astype(np.float32)
    guess = focal or 0.8 * width
    K = np.array([[guess, 0, width / 2], [0, guess, height / 2], [0, 0, 1]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    if focal:
        flags |= cv2.CALIB_FIX_FOCAL_LENGTH
    error, K, dist, rvecs, tvecs = cv2.calibrateCamera([board], [image], (width, height), K, np.zeros(5), flags=flags)
    calibration = Calibration(K, dist.ravel(), rvecs[0].ravel(), tvecs[0].ravel(), (width, height))
    return calibration, error


def dark_is_darker(frame, calibration):
    # Check that a1 and the squares of its color are the dark ones. If not, the board is turned by 90 degrees
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    centres = calibration.project([(*square_center(sq), 0) for sq in chess.SQUARES])
    level = [np.median(gray[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4]) for x, y in centres]
    is_dark = [(chess.square_file(sq) + chess.square_rank(sq)) % 2 == 0 for sq in chess.SQUARES]  # a1 is 0 + 0, so even means dark
    dark = np.mean([v for v, d in zip(level, is_dark) if d])
    light = np.mean([v for v, d in zip(level, is_dark) if not d])
    return dark < light


def draw_grid(frame, calibration):
    # Draw the lines between the squares, bent by the lens like the real ones, and the names of the four corner squares
    view = frame.copy()
    half = 4 * config.SQUARE_SIZE
    t = np.linspace(-half, half, 60)
    for i in range(9):
        a = -half + i * config.SQUARE_SIZE
        for line in (np.c_[t, a + 0 * t, 0 * t], np.c_[a + 0 * t, t, 0 * t]):
            cv2.polylines(view, [np.round(calibration.project(line)).astype(np.int32)], False, (255, 128, 0), 2)
    for square in (chess.A1, chess.H1, chess.H8, chess.A8):
        x, y = calibration.project([(*square_center(square), 0)])[0]
        cv2.putText(view, chess.square_name(square), (int(x) - 12, int(y) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return view


def preview(frame, calibration):
    # What we show before saving: the grid on the camera frame, next to the top-down view
    top_down = draw_squares(calibration.top_down(frame))
    height = frame.shape[0]
    top_down = cv2.resize(top_down, (height, height))
    return cv2.hconcat([draw_grid(frame, calibration), top_down])


def describe(calibration, error):
    # Describe the camera we found in a few lines, to see if it makes sense
    width, height = calibration.size
    fov_x = np.degrees(2 * np.arctan(width / 2 / calibration.focal))
    fov_y = np.degrees(2 * np.arctan(height / 2 / calibration.focal))
    x, y, z = calibration.camera_position()
    file, rank = int(np.floor(x / config.SQUARE_SIZE + 4)), int(np.floor(y / config.SQUARE_SIZE + 4))
    below = chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else "outside the board"
    return [
        f"Reprojection error {error:.2f} px: a few tenths is good, several pixels means the model does not fit",
        f"Focal length {calibration.focal:.0f} px, field of view {fov_x:.0f} x {fov_y:.0f} degrees, distortion k1 {calibration.dist[0]:+.3f}",
        f"Camera {z / config.SQUARE_SIZE:.1f} squares above the board, straight above: {below}",
    ]


def check(frame):
    # Calibrate on a frame of the empty board. Returns the calibration and a few lines that describe it, and raises a
    # RuntimeError if something is wrong
    calibration, error = calibrate(frame)
    if calibration is None:
        raise RuntimeError("Board not found: is it empty and all in view?")
    if calibration.camera_position()[2] <= 0:
        raise RuntimeError("The camera comes out below the board: the corners were found mirrored, try again")
    report = describe(calibration, error)
    if not dark_is_darker(frame, calibration):
        report.append("Warning: a1 and the squares of its color are brighter than the others: turn the board by 90 degrees, a light square at the right of each player")
    return calibration, report


def save(frame, calibration):
    # Save the calibration, along with the frame we made it on and the preview
    calibration.save()
    cv2.imwrite(str(config.CALIBRATION_FRAME), frame)
    cv2.imwrite(str(config.CALIBRATION_PREVIEW), preview(frame, calibration))
