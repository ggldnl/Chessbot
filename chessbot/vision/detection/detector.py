"""
Change detection, pixel by pixel on the camera image.

A frame is compared with the reference frame (the last one that matched the board), and the changed pixels
are checked against the footprints of the pieces some moves shift (see vision/footprints.py):
- the footprints must explain the changed pixels, up to MAX_UNEXPLAINED squares of area
- where the moves change what the camera sees, at least MIN_COVERAGE of the pixels must have changed.
  The pieces are drawn far to near, and a pixel should change if the color in front of it does: a piece
  hidden behind a closer one, or a white piece moving over where a white piece was, changes nothing

Frames are shrunk by DETECTION_SCALE first. Areas are in squares: the mean area of a square in the image.
"""

from dataclasses import dataclass

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import BOARD_PX, SQUARE_PX, game_square, square_origin
from chessbot.vision.footprints import outline

MIN_VISIBLE = 0.1  # area expected to change, in squares, below which a square is not checked
MIN_WRONG = 0.2  # share of a square's floor with unexplained change to report it

CHANGED_COLOR = (0, 0, 255)  # BGR
EXPECTED_COLOR = (0, 255, 0)


@dataclass
class Fit:
    # How well some moves explain the changed pixels
    moves: list  # from the position of the reference frame
    unexplained: float  # changed area outside their footprints, in squares
    coverage: dict  # {square they change: share of the pixels expected to change that did, None if too few}
    explained: np.ndarray  # their footprints, with the margin: where changes are explained

    @property
    def fits(self):
        return self.unexplained <= config.MAX_UNEXPLAINED and all(c is None or c >= config.MIN_COVERAGE for c in self.coverage.values())

    @property
    def min_coverage(self):
        values = [c for c in self.coverage.values() if c is not None]
        return min(values) if values else None


class Detector:

    def __init__(self, calibration, frame_shape):
        # frame_shape: shape of the camera frames
        scale = config.DETECTION_SCALE
        self.size = (round(frame_shape[1] * scale), round(frame_shape[0] * scale))  # width, height
        self.shape = (self.size[1], self.size[0])
        G = np.linalg.inv(calibration.H)  # top-down view -> camera image

        # Footprints and floors as cropped masks, {key: (y0, y1, x0, x1, mask)}, keys are top-down squares
        self.pieces = {(sq, t): self.crop(outline(calibration, sq, t) * scale) for sq in chess.SQUARES for t in chess.PIECE_TYPES}
        self.floors = {}
        self.base_y = {}  # image row of each square's centre, larger is closer to the camera
        for sq in chess.SQUARES:
            x, y = square_origin(sq)
            corners = np.array([[x, y], [x + SQUARE_PX, y], [x + SQUARE_PX, y + SQUARE_PX], [x, y + SQUARE_PX]], np.float64)
            self.floors[sq] = self.crop(cv2.perspectiveTransform(corners.reshape(-1, 1, 2), G).reshape(-1, 2) * scale)
            centre = np.array([[[x + SQUARE_PX / 2, y + SQUARE_PX / 2]]], np.float64)
            self.base_y[sq] = cv2.perspectiveTransform(centre, G)[0, 0, 1] * scale

        # Where pieces can show up: the board and the footprint of a king on every square
        corners = np.array([[0, 0], [BOARD_PX, 0], [BOARD_PX, BOARD_PX], [0, BOARD_PX]], np.float64)
        board = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), G).reshape(-1, 2) * scale
        self.square_area = cv2.contourArea(board.astype(np.float32)) / 64
        self.roi = np.zeros(self.shape, bool)
        self.paint(self.roi, self.crop(board))
        for sq in chess.SQUARES:
            self.paint(self.roi, self.pieces[sq, chess.KING])

        self.margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * config.FOOTPRINT_MARGIN + 1,) * 2)
        self.rendered = None  # (position key, render), the matcher asks for the same position many times

    def crop(self, polygon):
        # A polygon as a mask cropped to its bounding box, None if outside the image
        x0, y0 = np.maximum(np.floor(polygon.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(polygon.max(axis=0)).astype(int) + 1, self.size)
        if x1 <= x0 or y1 <= y0:
            return None
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round(polygon - (x0, y0)).astype(np.int32)], 1)
        return y0, y1, x0, x1, mask.astype(bool)

    @staticmethod
    def paint(canvas, cropped):
        if cropped is not None:
            y0, y1, x0, x1, mask = cropped
            canvas[y0:y1, x0:x1] |= mask

    def area(self, mask):
        # In squares
        return mask.sum() / self.square_area

    def shrink(self, frame):
        return cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

    def changed(self, before, after):
        # Pixels that changed between two shrunk frames, only where pieces can show up
        diff = cv2.absdiff(cv2.GaussianBlur(before, (5, 5), 0), cv2.GaussianBlur(after, (5, 5), 0)).max(axis=2)
        noise = np.median(diff[self.roi])  # light and exposure move every pixel a bit
        mask = ((diff > noise + config.PIXEL_THRESHOLD) & self.roi).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop isolated pixels
        return mask.astype(bool)

    def is_moving(self, previous, current):
        return self.area(self.changed(previous, current)) > config.MOTION_AREA

    def render(self, position, human_side):
        # Color in front at each pixel: 0 no piece, 1 white, 2 black. Far pieces first, near ones cover them
        out = np.zeros(self.shape, np.uint8)
        for sq in sorted(position.piece_map(), key=lambda sq: self.base_y[game_square(sq, human_side)]):
            piece = position.piece_at(sq)
            cropped = self.pieces[game_square(sq, human_side), piece.piece_type]
            if cropped is not None:
                y0, y1, x0, x1, mask = cropped
                out[y0:y1, x0:x1][mask] = 1 if piece.color == chess.WHITE else 2
        return out

    def render_cached(self, position, human_side):
        key = (position.board_fen(), human_side)
        if self.rendered is None or self.rendered[0] != key:
            self.rendered = (key, self.render(position, human_side))
        return self.rendered[1]

    def fit(self, changed, position, moves, human_side):
        # How well moves, played from position, explain the changed pixels. Squares are the game's
        after = position.copy(stack=False)
        for move in moves:
            after.push(move)
        touched = [sq for sq in chess.SQUARES if position.piece_at(sq) != after.piece_at(sq)]
        should_change = self.render_cached(position, human_side) != self.render(after, human_side)

        explained = np.zeros(self.shape, bool)
        coverage = {}
        for sq in touched:
            mask = np.zeros(self.shape, bool)
            for board in (position, after):
                if board.piece_at(sq):
                    self.paint(mask, self.pieces[game_square(sq, human_side), board.piece_at(sq).piece_type])
            explained |= mask
            expected = mask & should_change
            coverage[sq] = float(changed[expected].mean()) if self.area(expected) >= MIN_VISIBLE else None

        explained = cv2.dilate(explained.astype(np.uint8), self.margin).astype(bool)
        return Fit(list(moves), self.area(changed & ~explained), coverage, explained)

    def floor_changes(self, changed, human_side):
        # {game square: share of its floor that changed}
        shares = {}
        for sq in chess.SQUARES:
            floor = self.floors[game_square(sq, human_side)]
            if floor is not None:
                y0, y1, x0, x1, mask = floor
                shares[sq] = float(changed[y0:y1, x0:x1][mask].mean())
        return shares

    def wrong_squares(self, changed, fit, human_side):
        # Squares that do not look as fit expects: those of its moves that did not change, and those with unexplained change
        wrong = {sq for sq, c in fit.coverage.items() if c is not None and c < config.MIN_COVERAGE}
        unexplained = self.floor_changes(changed & ~fit.explained, human_side)
        wrong |= {sq for sq, share in unexplained.items() if share >= MIN_WRONG}
        if not wrong and fit.unexplained > config.MAX_UNEXPLAINED:
            worst = max(unexplained, key=unexplained.get, default=None)  # at least the square with most unexplained change
            if worst is not None and unexplained[worst] > 0:
                wrong.add(worst)
        return sorted(wrong)

    def draw(self, image, changed, explained=None):
        # Changed pixels in red on a copy of the shrunk frame, and the outline of the explained area in green
        tint = image.copy()
        tint[changed] = CHANGED_COLOR
        out = cv2.addWeighted(tint, 0.5, image, 0.5, 0)
        if explained is not None:
            contours, _ = cv2.findContours(explained.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, EXPECTED_COLOR, 1)
        return out
