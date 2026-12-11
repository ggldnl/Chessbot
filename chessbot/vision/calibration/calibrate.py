"""
Finds the board in the camera image and saves the calibration used by the vision: the homography to
the top-down view and the camera model built on it (see camera_model.py).

Run it with the board empty and the camera in its final position, then open
data/calibration_preview.png: a1-h1 must be on the human's side of the board (the bottom of the image).
If it's on the opposite side, run again with --flip.
Run it again every time the camera or the board move.

Usage:
    python -m chessbot.vision.calibration.calibrate
    python -m chessbot.vision.calibration.calibrate --flip
"""

import argparse

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.camera import Camera
from chessbot.vision.board import ROT180, SQUARE_PX, draw_squares, warp
from chessbot.vision.calibration.camera_model import calibrate_camera
from chessbot.vision.calibration.homography import find_homography
from chessbot.vision.recognition.dataset import CROP_ABOVE, king_length


# TODO adjust this
# Create missing folders if needed
for file in [config.CALIBRATION_FILE, config.CALIBRATION_FRAME, config.CALIBRATION_PREVIEW]:
    file.parent.mkdir(parents=True, exist_ok=True)


def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--flip", action="store_true", help="rotate the board by 180 degrees")
    args = parser.parse_args()

    # Save camera frame
    frame = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION).grab()
    cv2.imwrite(str(config.CALIBRATION_FRAME), frame)

    H = find_homography(frame)
    if H is None:
        print(f"Board not found, check the camera image in {config.CALIBRATION_FRAME}")
        return
    if args.flip:
        H = ROT180 @ H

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
    # What the camera model says, to tell at a glance if it makes sense
    fov_x = np.degrees(2 * np.arctan(width / 2 / calibration.focal))
    fov_y = np.degrees(2 * np.arctan(height / 2 / calibration.focal))
    print(f"Focal length {calibration.focal:.0f} px, field of view {fov_x:.0f} x {fov_y:.0f} degrees")

    x, y, z = calibration.camera_position()
    file, rank = int(x // SQUARE_PX), 7 - int(y // SQUARE_PX)
    below = chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else "outside the board"
    print(f"Camera {z / SQUARE_PX:.1f} squares above the board, straight above: {below}")

    longest = max(king_length(calibration, sq) for sq in chess.SQUARES)
    print(f"A king appears at most {longest:.2f} squares tall")
    if longest > CROP_ABOVE:
        print(f"Warning: kings do not fit in the recognizer's images (CROP_ABOVE = {CROP_ABOVE} squares in recognition/dataset.py)")


if __name__ == "__main__":
    main()
