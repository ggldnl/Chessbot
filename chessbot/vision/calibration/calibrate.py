"""
Finds the board in the camera image and saves the calibration used by the vision.

Run it with the board empty and the camera in its final position, then open
data/calibration_preview.png: a1-h1 must be on the human's side of the board (the bottom of the image).
If it's on the opposite side, run again with --flip.
Run it again every time the camera or the board move.

Usage:
    python -m chessbot.vision.calibration.calibrate
    python -m chessbot.vision.calibration.calibrate --flip
"""

import argparse
from pathlib import Path

import cv2

from chessbot import config
from chessbot.vision.camera import Camera
from chessbot.vision.board import ROT180, draw_squares, warp
from chessbot.vision.calibration.homography import find_homography, save_calibration


# TODO adjust this
# Create missing folders if needed
for file in [config.CALIBRATION_FILE, config.CALIBRATION_FRAME, config.CALIBRATION_PREVIEW]:
    file.parent.mkdir(parents=True, exist_ok=True)


def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--flip", action="store_true", help="rotate the board by 180 degrees")
    args = parser.parse_args()

    # Save camera frame
    frame = Camera(config.TOP_CAMERA_INDEX).grab()
    cv2.imwrite(str(config.CALIBRATION_FRAME), frame)

    H = find_homography(frame)
    if H is None:
        print(f"Board not found, check the camera image in {config.CALIBRATION_FRAME}")
        return
    if args.flip:
        H = ROT180 @ H

    save_calibration(H)
    cv2.imwrite(str(config.CALIBRATION_PREVIEW), draw_squares(warp(frame, H)))
    print(f"Calibration saved, check the square names in {config.CALIBRATION_PREVIEW}")


if __name__ == "__main__":
    main()
