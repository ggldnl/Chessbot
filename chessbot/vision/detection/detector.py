"""
Detection by color masking.

Each side has pieces of its own color (PIECE_COLORS), on a black and white board. Whatever their real color,
the pieces are only known as white and black from here on. The board has no color, so
a range of hue, saturation and value per piece color separates the pieces from it. Hue and saturation barely
move with the light. Hue is a circle cut at red: for a color across the cut, the hues outside the range are
taken instead of those inside it (hue_wraps).

Around the board there can be things with the color of the pieces (a table, a wall): those seen in the empty
board saved by the calibration are left out, with a margin since their color shifts with the light.

Each frame gives two masks, one per piece color. Against the masks of the reference frame (the last one that
matched the board), the pixels that turned on are pieces that appeared and those that turned off are pieces
that vanished.

The camera looks at the board from the side, so a piece leans away from it in the image and its base is the
part nearest to the camera. Taken on the board plane, the base gives the square. Pieces side by side, like
king and rook after castling, make a single blob: its near edge is split in strips across the view, each
giving a base. A piece standing in front can hide the base of a piece behind it: then the base is somewhere
between the edge seen and the piece in front, and the piece stands about at the centre of its square. A
vanished piece hidden like that needn't be a move: a piece arriving in front hides one that stays. If no
piece appeared at all, it must be one.

Frames are shrunk by DETECTION_SCALE first, and averaged over time against the camera noise (see vision.py). Areas are in squares (the mean area of a square in the image),
distances on the board plane in squares too.
"""

from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import BOARD_PX, SQUARE_PX, game_square, piece_height, square_origin

STRIP = 0.25  # width of the strips across the view, in squares at the blob's distance
BASE_BAND = 0.1  # pixels of a strip this far from its nearest one to the camera make its base
HIDDEN_GAP = 0.15  # a piece this far in front of a base hides it
STEP = 0.1  # sampling step towards the camera, in squares
MAX_HIDDEN = 4  # longest walk through the pieces in front of a hidden base, in squares
CENTRE_TOLERANCE = 0.25  # how far from the centre of its square a piece can stand, in squares
BACKGROUND_MARGIN = (5, 30, 255)  # widening of PIECE_COLORS (hue, saturation, value) for what is around the board

# BGR, mask tint of the white and black pieces whatever their real color, each outlined in the other one
MASK_COLORS = {chess.WHITE: (255, 255, 255), chess.BLACK: (0, 0, 0)}
APPEARED_COLOR = (0, 255, 0)
VANISHED_COLOR = (0, 0, 255)
BASE_COLOR = (0, 255, 255)


@dataclass
class Blob:
    # One or more pieces side by side that appeared or vanished
    color: chess.Color
    appeared: bool
    base: tuple  # nearest base to the camera in the shrunk frame (x, y), for drawing
    square: int  # game square under it, the nearest one it can be on if hidden, None if off the board
    hidden: bool  # a piece in front hides it
    squares: set  # game squares the move must explain: of all its bases if it appeared, of those in sight if it vanished
    maybe: set  # game squares of the hidden bases of a vanished blob: it can be a move from there, or not


@dataclass
class Changes:
    # Pieces that appeared and vanished since the reference frame
    blobs: list = field(default_factory=list)  # only those standing on the board
    appeared: dict = field(default_factory=dict)  # {color: mask}
    vanished: dict = field(default_factory=dict)


@dataclass
class Fit:
    # How well some moves explain the changes
    moves: list  # from the position of the reference frame
    squares: list  # squares they change
    fits: bool
    unseen: int  # changes they make that no blob shows, hidden by other pieces


def color_mask(hsv, low, high, hue_wraps):
    # Pixels of an HSV image inside the range (low, high). With hue_wraps, the hue outside low..high is taken instead
    (h0, s0, v0), (h1, s1, v1) = low, high
    mask = cv2.inRange(hsv, np.array((0, s0, v0), np.uint8), np.array((179, s1, v1), np.uint8))  # saturation and value
    hue = cv2.inRange(hsv[..., 0], h0, h1)
    if hue_wraps:
        hue = cv2.bitwise_not(hue)
    return cv2.bitwise_and(mask, hue)


def widened(low, high, hue_wraps, margin):
    # The range (low, high) widened by margin (hue, saturation, value) on each side
    (h0, s0, v0), (h1, s1, v1) = low, high
    h, s, v = margin
    if hue_wraps:
        h = -h  # the hues taken are outside h0..h1: narrowing that widens them
    return (max(h0 - h, 0), max(s0 - s, 0), max(v0 - v, 0)), (min(h1 + h, 179), min(s1 + s, 255), min(v1 + v, 255))


def expected_changes(before, after):
    # {(color, appeared): squares} where pieces of each color appear and vanish from before to after
    expected = {(color, appeared): set() for color in chess.COLORS for appeared in (True, False)}
    for sq in chess.SQUARES:
        old, new = before.piece_at(sq), after.piece_at(sq)
        old, new = (old.color if old else None), (new.color if new else None)
        if old != new:
            if old is not None:
                expected[old, False].add(sq)
            if new is not None:
                expected[new, True].add(sq)
    return expected


def compare(changes, position, moves):
    # For the moves played from position: the expected changes, the blobs they don't explain and the squares no blob shows
    after = position.copy(stack=False)
    for move in moves:
        after.push(move)
    expected = expected_changes(position, after)
    arrived = any(b.appeared for b in changes.blobs)  # else nothing can hide a piece that stayed
    unexplained = []
    for b in changes.blobs:
        must = b.squares if arrived else b.squares | b.maybe
        if must and not must & expected[b.color, b.appeared]:
            unexplained.append(b)
    unshown = {}
    for (color, appeared), squares in expected.items():
        shown = set().union(*(b.squares | b.maybe for b in changes.blobs if b.color == color and b.appeared == appeared))
        unshown[color, appeared] = squares - shown
    return expected, unexplained, unshown


def fit(changes, position, moves):
    """
    How well moves, played from position, explain the changes. Squares are the game's.
    Every blob must be one of their changes, and every piece they move must appear where they put it.
    A piece that vanishes needn't show, another can hide it
    """

    expected, unexplained, unshown = compare(changes, position, moves)
    fits = not unexplained and not any(unshown[color, True] for color in chess.COLORS)
    changed = sorted(set().union(*expected.values()))
    return Fit(list(moves), changed, fits, sum(len(squares) for squares in unshown.values()))


def wrong_squares(changes, position, moves):
    # Squares whose changes moves do not explain: unexpected pieces, and expected ones that did not appear
    _, unexplained, unshown = compare(changes, position, moves)
    wrong = {b.square for b in unexplained}
    for color in chess.COLORS:
        wrong |= unshown[color, True]
    return sorted(wrong)


class Detector:

    def __init__(self, calibration, frame_shape):
        # frame_shape: shape of the camera frames
        scale = config.DETECTION_SCALE
        self.size = (round(frame_shape[1] * scale), round(frame_shape[0] * scale))  # width, height
        self.shape = (self.size[1], self.size[0])
        S = np.diag([scale, scale, 1.0])
        self.H = calibration.H @ np.linalg.inv(S)  # shrunk frame -> top-down view
        self.G = np.linalg.inv(self.H)  # top-down view -> shrunk frame
        self.camera = calibration.camera_position()[:2]  # camera on the board plane, top-down pixels

        # Where pieces can show up: the board and up to the height of the tallest piece above it
        top = max(piece_height(t) for t in chess.PIECE_TYPES) * SQUARE_PX
        corners = [(x, y, z) for z in (0, top) for x, y in ((0, 0), (BOARD_PX, 0), (BOARD_PX, BOARD_PX), (0, BOARD_PX))]
        hull = cv2.convexHull((calibration.project(corners) * scale).astype(np.float32))
        board = cv2.perspectiveTransform(np.array([[[0, 0], [BOARD_PX, 0], [BOARD_PX, BOARD_PX], [0, BOARD_PX]]], np.float64), self.G)
        self.square_area = cv2.contourArea(board.astype(np.float32)) / 64
        roi = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
        on_board = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(on_board, np.round(board.reshape(-1, 2)).astype(np.int32), 1)
        self.on_board = on_board.astype(bool)

        # PIECE_COLORS as {color: (low, high, hue_wraps)}
        self.ranges = {}
        for color in chess.COLORS:
            c = config.PIECE_COLORS[chess.COLOR_NAMES[color]]
            self.ranges[color] = (c["low"], c["high"], c["hue_wraps"])

        empty = cv2.imread(str(config.CALIBRATION_FRAME))
        if empty is None:
            raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
        empty = self.hsv(self.shrink(empty))
        # self.roi = roi.astype(bool) & ~(self.background(empty) & ~self.on_board)
        self.roi = roi.astype(bool)

    @staticmethod
    def hsv(image):
        return cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)

    def background(self, hsv):
        # Pixels of the empty board's frame (hsv) with about the color of the pieces, at any brightness
        found = np.zeros(self.shape, np.uint8)
        for low, high, hue_wraps in self.ranges.values():
            low, high = widened(low, high, hue_wraps, BACKGROUND_MARGIN)
            found |= color_mask(hsv, low, high, hue_wraps)
        return cv2.dilate(found, np.ones((7, 7), np.uint8)).astype(bool)

    def shrink(self, frame):
        return cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

    def area(self, mask):
        # In squares
        return mask.sum() / self.square_area

    def masks(self, image):
        # {color: pixels with the color of its pieces}, of a shrunk frame
        hsv = self.hsv(image)
        masks = {}
        for color, (low, high, hue_wraps) in self.ranges.items():
            mask = color_mask(hsv, low, high, hue_wraps)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop isolated pixels
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill small holes
            masks[color] = mask.astype(bool) & self.roi
        return masks

    @staticmethod
    def difference(a, b):
        # Pixels in mask a and not in b, without the thin slivers left by pieces that barely moved
        diff = (a & ~b).astype(np.uint8)
        k = 2 * config.SLIVER_PX + 1
        return cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)

    @staticmethod
    def gray(image):
        # Blurred grayscale of a shrunk frame, for motion
        return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    def is_moving(self, still, current):
        """
        still: gray() of the board while nothing moved, current: gray() of a new frame.
        Brightness, not the piece masks: pixels near the edge of a color range flicker with the camera noise,
        while a hand, a piece or the arm moving changes the brightness a lot. The change of the whole view
        (exposure) is taken out first. Only the board counts: whatever moves to play crosses it, while the
        player behind it moves all the time
        """

        diff = current.astype(np.int16) - still.astype(np.int16)
        diff -= np.int16(np.median(diff[self.on_board]))
        changed = ((np.abs(diff) > config.MOTION_LEVEL) & self.on_board).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop isolated pixels
        return self.area(changed) > config.MOTION_AREA

    def to_board(self, points):
        # Shrunk frame points (n, 2) to top-down pixels
        return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_image(self, point):
        x, y = cv2.perspectiveTransform(np.asarray(point, np.float64).reshape(1, 1, 2), self.G)[0, 0]
        return int(round(x)), int(round(y))

    @staticmethod
    def square_at(point):
        # Top-down square under a top-down point, None if off the board
        x, y = point
        if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
            return None
        return chess.square(7 - int(x // SQUARE_PX), int(y // SQUARE_PX))

    def distance(self, square):
        # From the camera to the centre of a top-down square, on the board plane
        x, y = square_origin(square)
        return np.linalg.norm(np.array([x, y]) + SQUARE_PX / 2 - self.camera)

    def is_hidden(self, front, others):
        # True if others (a mask of pieces) shows a piece at the top-down point front
        x, y = self.to_image(front)
        r = 2
        window = others[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        return bool(window.any())

    def base(self, points, others, human_side):
        """
        Base of the board points (n, 2) of a strip: its square, its index in points, if hidden and the squares it can be on.
        others: mask of the other pieces in the current frame, that can hide it
        """

        distance = np.linalg.norm(points - self.camera, axis=1)
        band = np.nonzero(distance <= distance.min() + BASE_BAND * SQUARE_PX)[0]
        front = points[band].mean(axis=0)  # front edge of the base
        away = (front - self.camera) / np.linalg.norm(front - self.camera)  # direction away from the camera
        centre = front + config.BASE_RADIUS * SQUARE_PX * away
        square = self.square_at(centre)
        hidden = self.is_hidden(front - HIDDEN_GAP * SQUARE_PX * away, others)
        squares = {square} if square is not None else set()
        if hidden:
            # Walk towards the camera through the pieces in front, to the front of their bases
            reach = HIDDEN_GAP
            while reach < MAX_HIDDEN and self.is_hidden(front - (reach + STEP) * SQUARE_PX * away, others):
                reach += STEP
            # The base is in front of the edge seen, and the walk ends at the centre of the piece in front: the
            # piece stands on a square with its centre in between, at least half a square behind that piece
            farthest = np.linalg.norm(centre - self.camera) + CENTRE_TOLERANCE * SQUARE_PX
            nearest = farthest - (reach + CENTRE_TOLERANCE - 0.5) * SQUARE_PX
            squares, square = set(), None
            for t in np.arange(0, reach + STEP / 2, STEP):
                sq = self.square_at(centre - t * SQUARE_PX * away)
                if sq is not None and nearest < self.distance(sq) <= farthest:
                    square = sq if square is None else square
                    squares.add(sq)
        squares = {game_square(sq, human_side) for sq in squares}
        square = game_square(square, human_side) if square is not None else None
        return square, band[np.argmin(distance[band])], hidden, squares

    def blob(self, mask, color, appeared, pieces, human_side):
        # A Blob from its mask. pieces: masks of the current frame
        ys, xs = np.nonzero(mask)
        points = self.to_board(np.column_stack([xs, ys]))
        offset = points - self.camera
        bearing = np.arctan2(offset[:, 1], offset[:, 0])
        width = STRIP * SQUARE_PX / np.linalg.norm(offset, axis=1).mean()  # strip width as an angle
        strips = np.floor((bearing - bearing.min()) / width).astype(int)
        others = (pieces[chess.WHITE] | pieces[chess.BLACK]) & ~mask

        nearest, squares, maybe = None, set(), set()
        for strip in np.unique(strips):
            index = np.nonzero(strips == strip)[0]
            square, i, hidden, possible = self.base(points[index], others, human_side)
            if appeared or not hidden:
                squares |= possible
            else:
                maybe |= possible
            distance = np.linalg.norm(offset[index[i]])
            if nearest is None or distance < nearest[0]:
                nearest = (distance, (int(xs[index[i]]), int(ys[index[i]])), square, hidden)
        _, base, square, hidden = nearest
        if square is None and squares | maybe:
            square = min(squares | maybe)  # the nearest base is off the board but another is on it
        return Blob(color, appeared, base, square, hidden, squares, maybe - squares)

    def changes(self, reference, current, human_side):
        # reference, current: masks of the reference and of the current frame
        changes = Changes()
        min_pixels = config.MIN_BLOB_AREA * self.square_area
        for color in chess.COLORS:
            changes.appeared[color] = self.difference(current[color], reference[color])
            changes.vanished[color] = self.difference(reference[color], current[color])
            for appeared, diff in ((True, changes.appeared[color]), (False, changes.vanished[color])):
                count, labels, stats, _ = cv2.connectedComponentsWithStats(diff.astype(np.uint8), connectivity=8)
                for i in range(1, count):
                    if stats[i, cv2.CC_STAT_AREA] < min_pixels:
                        continue
                    blob = self.blob(labels == i, color, appeared, current, human_side)
                    if blob.square is not None:  # pieces put beside the board are not part of the game
                        changes.blobs.append(blob)
        return changes

    def draw_masks(self, image, masks):
        # The piece masks on a copy of the shrunk frame, white pieces in white, black ones in black, the area searched outlined
        tint = image.copy()
        for color, mask in masks.items():
            tint[mask] = MASK_COLORS[color]
        out = cv2.addWeighted(tint, 0.6, image, 0.4, 0)
        for color, mask in masks.items():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, MASK_COLORS[not color], 1)
        contours, _ = cv2.findContours(self.roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, BASE_COLOR, 1)
        return out

    def draw(self, image, changes):
        # Appeared pixels in green and vanished in red on a copy of the shrunk frame, each base with its square
        tint = image.copy()
        for color in chess.COLORS:
            tint[changes.appeared[color]] = APPEARED_COLOR
            tint[changes.vanished[color]] = VANISHED_COLOR
        out = cv2.addWeighted(tint, 0.5, image, 0.5, 0)
        for blob in changes.blobs:
            cv2.circle(out, blob.base, 3, BASE_COLOR, -1 if not blob.hidden else 1)
            name = chess.square_name(blob.square) + ("?" if blob.hidden else "")
            cv2.putText(out, name, (blob.base[0] + 5, blob.base[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, BASE_COLOR, 1)
        return out
