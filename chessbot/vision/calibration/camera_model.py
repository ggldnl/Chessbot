"""
The calibration: where the board is, and how any point on it or above it appears in the camera image.

The homography H maps the camera image to the top-down view (see vision/board.py), but it only knows
the board plane. Taking the board as the plane z = 0, with x and y in top-down pixels, the inverse of H
is K [r1 r2 t]: K the camera matrix, r1 and r2 the board's two directions seen from the camera, t where
the board is. So the full camera model comes from the homography: up from the board is r3 = r1 x r2,
and points above the board can be projected too, such as the top of a piece.

K assumes square pixels and the optical centre in the middle of the image, so only the focal length is
unknown, and the homography gives it as well (r1 and r2 must be perpendicular and of the same length).
That fails when the camera looks at the board almost straight on: then set CAMERA_FOCAL_PX in config.py.
Lens distortion is ignored. The derivation and the checks are in notebooks/upright_crops.ipynb.
"""

from dataclasses import dataclass

import numpy as np

from chessbot import config
from chessbot.vision.board import SQUARE_PX, square_origin


@dataclass
class Calibration:
    H: np.ndarray  # camera image -> top-down view
    K: np.ndarray  # camera matrix
    R: np.ndarray  # columns: the board's x, y and up directions, seen from the camera
    t: np.ndarray  # the origin of the top-down view (the outer corner of a8), seen from the camera

    @property
    def focal(self):
        return self.K[0, 0]

    def camera_position(self):
        # Where the camera is: x, y in top-down pixels and the height above the board, in top-down pixels too
        return np.linalg.solve(self.R, -self.t)

    def project(self, points):
        # Board points (x, y, height), all in top-down pixels, to camera pixels
        camera_points = np.asarray(points, np.float64).reshape(-1, 3) @ self.R.T + self.t
        pixels = camera_points @ self.K.T
        return pixels[:, :2] / pixels[:, 2:]

    def piece_axis(self, square, height):
        """
        Base and top of a piece standing in the middle of square, height squares tall, in camera pixels,
        and the size of a square at that spot of the image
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
    Focal length in pixels from G, the homography from the board to the camera image, None if it cannot tell.
    With the image centre as origin K = diag(f, f, 1), and the conditions r1 . r2 = 0 and |r1| = |r2|
    are each linear in w = 1 / f^2: both are solved together by least squares
    """

    width, height = image_size
    Gc = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]]) @ G
    (a1, b1, c1), (a2, b2, c2) = Gc[:, 0], Gc[:, 1]
    A = np.array([a1 * a2 + b1 * b2, a1**2 + b1**2 - a2**2 - b2**2])  # the two conditions as w * A + C = 0
    C = np.array([c1 * c2, c1**2 - c2**2])
    w = -(A @ C) / (A @ A)
    return 1 / np.sqrt(w) if w > 0 else None


def calibrate_camera(H, image_size, focal=config.CAMERA_FOCAL_PX):
    """
    The calibration from the homography H of a camera image of image_size (width, height).
    focal: in pixels, None to estimate it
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
        scale = -scale  # the board is in front of the camera: t must have z > 0
    r1, r2, t = M[:, 0] / scale, M[:, 1] / scale, M[:, 2] / scale
    up = np.cross(r1, r2)
    up /= np.linalg.norm(up)
    if up @ -t < 0:
        up = -up  # up points from the board towards the camera
    return Calibration(H, K, np.column_stack([r1, r2, up]), t)
