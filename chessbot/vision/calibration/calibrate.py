"""
Saves the calibration: the homography to the top-down view and the camera model.

Run it with the empty board, then check data/calibration_preview.png: the grid must lie on the squares,
robot's side at the bottom, a1-h1 at the top. Run it again whenever the camera or the board move.

Usage:
    python -m chessbot.vision.calibration.calibrate
"""

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.camera import Camera
from chessbot.vision.board import SQUARE_PX, draw_squares, warp
from chessbot.vision.calibration.camera_model import calibrate_camera
from chessbot.vision.calibration.homography import find_homography
from chessbot.vision.recognition.dataset import CROP_ABOVE, king_length


# TODO adjust this
# Create missing folders if needed
for file in [config.CALIBRATION_FILE, config.CALIBRATION_FRAME, config.CALIBRATION_PREVIEW]:
    file.parent.mkdir(parents=True, exist_ok=True)


def main():
    # Save camera frame
    frame = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION).grab()
    cv2.imwrite(str(config.CALIBRATION_FRAME), frame)

    H = find_homography(frame)
    if H is None:
        print(f"Board not found, check the camera image in {config.CALIBRATION_FRAME}")
        return

    height, width = frame.shape[:2]
    try:
        calibration = calibrate_camera(H, (width, height))
    except ValueError as error:
        print(error)
        return
    describe(calibration, width, height)

    calibration.save()
    cv2.imwrite(str(config.CALIBRATION_PREVIEW), draw_squares(warp(frame, H)))
    print(f"Calibration saved, check the square names in {config.CALIBRATION_PREVIEW}")


def describe(calibration, width, height):
    # Print the camera model, to check it
    fov_x = np.degrees(2 * np.arctan(width / 2 / calibration.focal))
    fov_y = np.degrees(2 * np.arctan(height / 2 / calibration.focal))
    print(f"Focal length {calibration.focal:.0f} px, field of view {fov_x:.0f} x {fov_y:.0f} degrees")

    x, y, z = calibration.camera_position()
    file, rank = 7 - int(x // SQUARE_PX), int(y // SQUARE_PX)  # as square_origin() in board.py
    below = chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else "outside the board"
    print(f"Camera {z / SQUARE_PX:.1f} squares above the board, straight above: {below}")

    longest = max(king_length(calibration, sq) for sq in chess.SQUARES)
    print(f"A king appears at most {longest:.2f} squares tall")
    if longest > CROP_ABOVE:
        print(f"Warning: kings do not fit in the recognizer's images (CROP_ABOVE = {CROP_ABOVE} squares in recognition/dataset.py)")


if __name__ == "__main__":
    main()
