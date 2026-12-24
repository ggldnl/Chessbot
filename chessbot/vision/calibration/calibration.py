"""
Calibration of the top camera: it tells where any point on the board, or above it, ends up in the image.

It's a pinhole camera, plus one coefficient of radial distortion because the lens bends straight lines near the edges of the
image, and the position of the camera over the board. calibrate.py measures all this on a picture of the empty board.
Thanks to it we can get:
- the top-down view of the board, with or without what is around it
- the box around a piece standing on a square, which is what YOLO learns to draw
- the part of the image where the pieces can be, so YOLO doesn't have to look at the rest

It only works for frames of the same size as the one it was made on.
"""

import json
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import BOARD_PX, square_center, view_to_board

FRAME_BOARD = 0.8  # in top_down_frame(), how much of the height of the image the board takes
CROP_MARGIN = 10  # extra pixels we leave around the pieces when we crop the image

_current = {}  # cache of Calibration.current(), as {path: (modification time, Calibration)}


@dataclass
class Calibration:
    K: np.ndarray  # camera matrix
    dist: np.ndarray  # distortion coefficients, in the order OpenCV wants
    rvec: np.ndarray  # rotation from the board to the camera, as a Rodrigues vector
    tvec: np.ndarray  # translation from the board to the camera, in metres
    size: tuple  # width and height of the frames
    views: dict = field(default_factory=dict, repr=False)  # tables to warp the top-down views, slow to compute so we keep them

    @classmethod
    def load(cls, path=config.CALIBRATION_FILE):
        if not path.exists():
            raise FileNotFoundError("No board calibration: calibrate the board on the dashboard's Board tab")
        return cls.from_json(json.loads(path.read_text()))

    @classmethod
    def current(cls, path=config.CALIBRATION_FILE):
        # The saved calibration, or None if there isn't one. We only read the file again when it changes: this way
        # everyone gets a new calibration right away, and we don't compute the top-down tables again for nothing
        if not path.exists():
            return None
        changed = path.stat().st_mtime
        if _current.get(path, (None,))[0] != changed:
            _current[path] = (changed, cls.load(path))
        return _current[path][1]

    def save(self, path=config.CALIBRATION_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def from_json(cls, data):
        return cls(np.array(data["K"], float), np.array(data["dist"], float), np.array(data["rvec"], float), np.array(data["tvec"], float), tuple(data["size"]))

    def to_json(self):
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "rvec": self.rvec.tolist(), "tvec": self.tvec.tolist(), "size": list(self.size)}

    @property
    def focal(self):
        return self.K[0, 0]

    def camera_position(self):
        # Where the camera is, measured from the centre of the board in metres
        R, _ = cv2.Rodrigues(self.rvec)
        return -R.T @ self.tvec

    def check_size(self, frame):
        height, width = frame.shape[:2]
        if (width, height) != tuple(self.size):
            raise RuntimeError(f"The calibration was made on {self.size[0]}x{self.size[1]} frames, the camera gives {width}x{height}: calibrate again")

    def project(self, points):
        # From (n, 3) points on or above the board, in metres, to (n, 2) pixels in the image
        points = np.asarray(points, np.float64).reshape(-1, 1, 3)
        pixels, _ = cv2.projectPoints(points, self.rvec, self.tvec, self.K, self.dist)
        return pixels.reshape(-1, 2)

    def outline(self, steps=20):
        # The edge of the board in the image, as a polygon. The lens bends it, so we need several points (steps) per side
        half = 4 * config.SQUARE_SIZE
        t = np.linspace(-half, half, steps, endpoint=False)
        sides = [np.c_[t, -half + 0 * t], np.c_[half + 0 * t, t], np.c_[-t, half + 0 * t], np.c_[-half + 0 * t, -t]]
        points = np.vstack(sides)
        return self.project(np.c_[points, 0 * points[:, 0]])

    def box_of(self, square, height, radius):
        # The box around a cylinder standing in the middle of a square, as x0, y0, x1, y1 in pixels
        x, y = square_center(square)
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[x + radius * np.cos(angles), y + radius * np.sin(angles)]
        pixels = self.project(np.vstack([np.c_[ring, 0 * angles], np.c_[ring, 0 * angles + height]]))
        return (*(pixels.min(0) - config.BOX_MARGIN), *(pixels.max(0) + config.BOX_MARGIN))

    def piece_box(self, square, piece_type):
        # The box around a piece on a square. We pretend the piece is a cylinder as wide as its base
        size = config.PIECES[chess.piece_name(piece_type)]
        return self.box_of(square, size["height"], size["radius"])

    def crop_region(self):
        # The part of the image where the pieces can be, as x0, y0, x1, y1 in whole pixels
        height = max(p["height"] for p in config.PIECES.values())
        radius = max(p["radius"] for p in config.PIECES.values())
        boxes = np.array([self.box_of(square, height, radius) for square in chess.SQUARES])
        x0, y0 = np.maximum(boxes[:, :2].min(0) - CROP_MARGIN, 0).astype(int)
        x1, y1 = np.minimum(boxes[:, 2:].max(0) + CROP_MARGIN, self.size).astype(int)
        return x0, y0, x1, y1

    def warp_maps(self, u, v):
        # Tables for cv2.remap, to build a view from above. u and v say which point of the top-down view (see
        # vision/board.py) each pixel of the new view shows
        x, y = view_to_board(u, v)
        points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        pixels = self.project(points)
        # Our lens model is only good near the board. Far from it, it folds back on itself and we would see a second,
        # mirrored copy of the image. So we drop the points where the distorted radius stops growing with the real
        # one, and those behind the camera
        R, _ = cv2.Rodrigues(self.rvec)
        X, Y, Z = R @ points.T + self.tvec.reshape(3, 1)
        r2 = (X**2 + Y**2) / Z**2
        pixels[(Z <= 0) | (1 + 3 * self.dist[0] * r2 <= 0)] = -1000  # outside the image, so they come out black
        pixels = pixels.astype(np.float32).reshape(*x.shape, 2)
        return cv2.convertMaps(pixels[:, :, 0], pixels[:, :, 1], cv2.CV_16SC2)

    def top_down(self, image):
        # The board seen from straight above, without the distortion of the lens and with the robot's side at the
        # bottom (see vision/board.py). Only the board is in it, BOARD_PX wide
        if "board" not in self.views:
            v, u = np.mgrid[0:BOARD_PX, 0:BOARD_PX].astype(np.float64)
            self.views["board"] = self.warp_maps(u, v)
        return cv2.remap(image, *self.views["board"], cv2.INTER_LINEAR)

    def top_down_frame(self, image):
        # Like top_down(), but we also see what is around the board. It's as large as the camera frames
        self.check_size(image)
        if "frame" not in self.views:
            width, height = self.size
            scale = BOARD_PX / (FRAME_BOARD * height)
            v, u = np.mgrid[0:height, 0:width].astype(np.float64)
            self.views["frame"] = self.warp_maps((u - width / 2) * scale + BOARD_PX / 2, (v - height / 2) * scale + BOARD_PX / 2)
        return cv2.remap(image, *self.views["frame"], cv2.INTER_LINEAR)
