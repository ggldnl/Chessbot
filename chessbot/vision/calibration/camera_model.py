"""
Camera model from the calibration, to project points on or above the board into the image.

With the board as the plane z = 0 in top-down pixels, inv(H) = K [r1 r2 t], and r3 = r1 x r2 points up.
K has square pixels and the centre in the middle, the focal length is estimated from H
(or set CAMERA_FOCAL_PX if the camera looks almost straight down). No lens distortion.
Details in notebooks/upright_crops.ipynb.
"""

from dataclasses import dataclass

import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX, square_origin


@dataclass
class Calibration:
    H: np.ndarray  # camera image -> top-down view
    K: np.ndarray  # camera matrix
    R: np.ndarray  # board x, y and up directions in camera frame
    t: np.ndarray  # top-down origin (outer corner of h1) in camera frame

    @property
    def focal(self):
        return self.K[0, 0]

    def camera_position(self):
        # Camera x, y and height, in top-down pixels
        return np.linalg.solve(self.R, -self.t)

    def project(self, points):
        # Board points (x, y, height) in top-down pixels to camera pixels
        camera_points = np.asarray(points, np.float64).reshape(-1, 3) @ self.R.T + self.t
        pixels = camera_points @ self.K.T
        return pixels[:, :2] / pixels[:, 2:]

    def piece_axis(self, square, height):
        """
        Base and top in camera pixels of a piece on square, height in squares, and the square size there
        """

        x0, y0 = square_origin(square)
        x, y = x0 + SQUARE_PX / 2, y0 + SQUARE_PX / 2
        base, top, left, right, far, near = self.project([
            (x, y, 0), (x, y, height * SQUARE_PX),
            (x0, y, 0), (x0 + SQUARE_PX, y, 0), (x, y0, 0), (x, y0 + SQUARE_PX, 0),
        ])
        size = (np.linalg.norm(right - left) + np.linalg.norm(near - far)) / 2
        return base, top, size

    def save(self, path=config.CALIBRATION_FILE):
        np.savez(path, H=self.H, K=self.K, R=self.R, t=self.t)


def load_calibration(path=config.CALIBRATION_FILE):
    if not path.exists():
        raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
    data = np.load(path)
    return Calibration(data["H"], data["K"], data["R"], data["t"])


def estimate_focal(G, image_size):
    """
    Focal length from G (board to image), None if it fails.
    r1 . r2 = 0 and |r1| = |r2| are linear in w = 1 / f^2, solved with least squares
    """

    width, height = image_size
    Gc = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]]) @ G
    (a1, b1, c1), (a2, b2, c2) = Gc[:, 0], Gc[:, 1]
    A = np.array([a1 * a2 + b1 * b2, a1**2 + b1**2 - a2**2 - b2**2])  # conditions as w * A + C = 0
    C = np.array([c1 * c2, c1**2 - c2**2])
    w = -(A @ C) / (A @ A)
    return 1 / np.sqrt(w) if w > 0 else None


def calibrate_camera(H, image_size, focal=config.CAMERA_FOCAL_PX):
    """
    Calibration from H and image_size (width, height). focal in pixels, None to estimate it
    """

    G = np.linalg.inv(H)  # top-down view -> camera image
    G /= G[2, 2]
    if focal is None:
        focal = estimate_focal(G, image_size)
        if focal is None:
            raise ValueError("Cannot estimate the focal length, the camera looks at the board almost straight on: set CAMERA_FOCAL_PX in config.py")

    width, height = image_size
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    M = np.linalg.inv(K) @ G  # = scale * [r1 r2 t]
    scale = (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    if M[2, 2] < 0:
        scale = -scale  # board in front of the camera
    r1, r2, t = M[:, 0] / scale, M[:, 1] / scale, M[:, 2] / scale
    up = np.cross(r1, r2)
    up /= np.linalg.norm(up)
    if up @ -t < 0:
        up = -up  # up towards the camera
    return Calibration(H, K, np.column_stack([r1, r2, up]), t)
