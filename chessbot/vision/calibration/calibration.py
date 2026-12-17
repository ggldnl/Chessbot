"""
Calibration of the top camera, the only access to the calibration file.

A pinhole camera with one coefficient of radial distortion (the lens bends straight lines near the edges of the
image), and its pose over the board, measured by calibrate.py on one frame of the empty board. It projects
points of the board frame (see vision/board.py) into the camera image, which gives:
- the top-down view of the board
- the box around a piece standing on a square, as YOLO sees it
- the part of the image where pieces on the board can be, the crop YOLO looks at

It only holds for frames of the size it was made at.
"""

import json
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import BOARD_PX, square_center, view_to_board

CROP_MARGIN = 10  # pixels added around the boxes of all the squares to make the crop

_current = {}  # {path: (modification time, Calibration)}, for Calibration.current()


@dataclass
class Calibration:
    K: np.ndarray  # camera matrix
    dist: np.ndarray  # distortion coefficients, as OpenCV wants them
    rvec: np.ndarray  # board frame -> camera frame rotation, as a Rodrigues vector
    tvec: np.ndarray  # and translation, in metres
    size: tuple  # width and height of the frames
    views: dict = field(default_factory=dict, repr=False)  # top-down remap tables, by margin

    @classmethod
    def load(cls, path=config.CALIBRATION_FILE):
        if not path.exists():
            raise FileNotFoundError("No board calibration: calibrate the board on the dashboard's Board tab")
        return cls.from_json(json.loads(path.read_text()))

    @classmethod
    def current(cls, path=config.CALIBRATION_FILE):
        # The saved calibration, None if there is none. The same object until the file changes, so that its
        # top-down tables are kept, and a new calibration is picked up by everyone using it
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
        # In the board frame, metres
        R, _ = cv2.Rodrigues(self.rvec)
        return -R.T @ self.tvec

    def check_size(self, frame):
        height, width = frame.shape[:2]
        if (width, height) != tuple(self.size):
            raise RuntimeError(f"The calibration was made on {self.size[0]}x{self.size[1]} frames, the camera gives {width}x{height}: calibrate again")

    def project(self, points):
        # Board frame points (n, 3) in metres to image pixels (n, 2)
        points = np.asarray(points, np.float64).reshape(-1, 1, 3)
        pixels, _ = cv2.projectPoints(points, self.rvec, self.tvec, self.K, self.dist)
        return pixels.reshape(-1, 2)

    def outline(self, steps=20):
        # Edge of the board in the image, as a polygon: the lens bends it, so each side has steps points
        half = 4 * config.SQUARE_SIZE
        t = np.linspace(-half, half, steps, endpoint=False)
        sides = [np.c_[t, -half + 0 * t], np.c_[half + 0 * t, t], np.c_[-t, half + 0 * t], np.c_[-half + 0 * t, -t]]
        points = np.vstack(sides)
        return self.project(np.c_[points, 0 * points[:, 0]])

    def box_of(self, square, height, radius):
        # Box (x0, y0, x1, y1) in pixels around a cylinder standing on the centre of square
        x, y = square_center(square)
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[x + radius * np.cos(angles), y + radius * np.sin(angles)]
        pixels = self.project(np.vstack([np.c_[ring, 0 * angles], np.c_[ring, 0 * angles + height]]))
        return (*(pixels.min(0) - config.BOX_MARGIN), *(pixels.max(0) + config.BOX_MARGIN))

    def piece_box(self, square, piece_type):
        # Box around a piece of piece_type on square, modelled as a cylinder with the radius of its base
        size = config.PIECES[chess.piece_name(piece_type)]
        return self.box_of(square, size["height"], size["radius"])

    def crop_region(self):
        # Part of the image where pieces on the board can be, as integer x0, y0, x1, y1
        height = max(p["height"] for p in config.PIECES.values())
        radius = max(p["radius"] for p in config.PIECES.values())
        boxes = np.array([self.box_of(square, height, radius) for square in chess.SQUARES])
        x0, y0 = np.maximum(boxes[:, :2].min(0) - CROP_MARGIN, 0).astype(int)
        x1, y1 = np.minimum(boxes[:, 2:].max(0) + CROP_MARGIN, self.size).astype(int)
        return x0, y0, x1, y1

    def top_down(self, image, margin=0):
        """
        Top-down view of the board plane, robot's side at the bottom (see vision/board.py), without the lens
        distortion. margin: pixels of the view around the board on each side
        """

        if margin not in self.views:
            side = BOARD_PX + 2 * margin
            v, u = np.mgrid[0:side, 0:side].astype(np.float64) - margin
            x, y = view_to_board(u, v)
            pixels = self.project(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]).astype(np.float32)
            self.views[margin] = cv2.convertMaps(pixels[:, 0].reshape(side, side), pixels[:, 1].reshape(side, side), cv2.CV_16SC2)
        map1, map2 = self.views[margin]
        return cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
