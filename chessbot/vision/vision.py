"""
Watches the board with the top camera: tells which color stands on the human's side before a game, and
when a move has been played during it.

Before the game the sides reader tells which color the pieces on the human's side are: the game is
played with that color, and from then on the squares are named as the game names them.

Each step() of the game looks at one frame:
1. detection between consecutive frames tells if something is moving (a hand, a piece, the arm)
2. when nothing has moved for SETTLE_SECONDS the board is settled: the frame is compared with
   the reference frame (detection) and the pieces are recognized (recognition)
3. the matcher looks for the legal move that explains both

The reference is the last settled frame that showed the board as expected, so it never contains a hand.
A piece held in the hand, a hand resting on the board, pieces swapped by mistake: none of them
is a legal move, so no move is returned and the squares that look wrong are reported.

The game loop uses three methods:
- wait_for_my_color(): before the game, returns the color on the human's side once the board is set up
- wait_for_move(): our turn, returns the move we play on the board
- wait_for_robot_move(): the robot's move is on the game board, watch until the physical board shows it too

The game board is only read here: the game loop pushes the moves.
The last results stay in `sides` and `last`, for the dashboard.
"""

import logging
import time
from dataclasses import dataclass, field

import chess
import cv2

from chessbot import config
from chessbot.vision.board import warp
from chessbot.vision.calibration.camera_model import load_calibration
from chessbot.vision.detection.changes import is_moving, square_changes
from chessbot.vision.matcher import match_move, touched_squares
from chessbot.vision.recognition.dataset import label_of, square_images
from chessbot.vision.recognition.model import PieceRecognizer
from chessbot.vision.sides.sides import SideReader

log = logging.getLogger(__name__)


@dataclass
class Result:
    frame: object = None  # the camera image
    top_down: object = None  # its top-down view, seen from the white side
    settled: bool = False
    settled_for: float = 0  # seconds since the board settled
    changes: dict = field(default_factory=dict)  # {square: difference from the reference frame}
    probs: dict = None  # {square: {label: probability}}, only when settled
    move: chess.Move = None  # the detected move, only when settled
    wrong: list = field(default_factory=list)  # squares that do not look as expected
    expected: chess.Board = None  # the position the camera was compared with


def describe(result):
    # "d1 should be white queen, e4 should be white pawn"
    return ", ".join(f"{chess.square_name(sq)} should be {label_of(result.expected.piece_at(sq)).replace('_', ' ')}" for sq in result.wrong)


class Vision:

    def __init__(self, board, camera, model_file=config.MODEL_FILE):
        self.board = board
        self.camera = camera
        self.recognizer = PieceRecognizer(model_file)
        self.calibration = load_calibration()
        self.side_reader = SideReader(self.calibration)
        self.human_side = chess.WHITE  # the color on the human's side of the board, set by wait_for_my_color()
        self.sides = None  # the last read of the sides
        self.reference = None  # the last settled frame that showed the board as expected
        self.previous = None  # the top-down view before, to tell if something is moving
        self.last_motion = time.time()
        self.next_step = 0  # time of the next step, to look at VISION_FPS
        self.reported = None  # the wrong squares last reported, to report each problem once
        self.early_move = None  # our move, if it was played before the robot's move was confirmed
        self.last = None  # the last result

    def to_top_down(self, frame):
        # The top-down view of a camera image seen from the white side, where board.py finds the squares of the game
        top_down = warp(frame, self.calibration.H)
        if self.human_side == chess.BLACK:  # the calibration names the squares as if white were on the human's side
            top_down = cv2.rotate(top_down, cv2.ROTATE_180)
        return top_down

    def square_images(self, frame):
        # The recognizer's image of every square, named after the squares of the game
        images = square_images(frame, self.calibration)
        if self.human_side == chess.BLACK:  # the calibration names the squares as if white were on the human's side: a1 is where h8 is
            images = {63 - sq: image for sq, image in images.items()}
        return images

    def look(self):
        # The next frame, at VISION_FPS, its top-down view and for how long the board has been settled (negative: not yet)
        time.sleep(max(0, self.next_step - time.time()))
        self.next_step = time.time() + 1 / config.VISION_FPS

        frame = self.camera.grab()
        top_down = self.to_top_down(frame)
        if self.previous is None or is_moving(self.previous, top_down):
            self.last_motion = time.time()
        self.previous = top_down
        return frame, top_down, time.time() - self.last_motion - config.SETTLE_SECONDS

    def wait_for_my_color(self):
        """
        Before a game: watch until the board is settled and the pieces on its two sides tell the colors apart.
        Returns the color on the human's side: the game is seen from there until the next call
        """
        reported = False
        while True:
            frame, _, settled_for = self.look()
            if settled_for < 0:
                continue
            self.sides = self.side_reader.read(frame)
            if self.sides.human is not None:
                self.human_side = self.sides.human
                self.previous = None  # the top-down view turns with the human's side
                log.info("%s on your side", chess.COLOR_NAMES[self.human_side].capitalize())
                return self.human_side
            if settled_for > config.REPORT_SECONDS and not reported:
                log.warning("Cannot tell the colors apart: set up the pieces for a new game, white on one side and black on the other")
                reported = True

    def start(self):
        # Start watching the game: the current frame is the reference, it must show the game board
        self.reference = self.to_top_down(self.camera.grab())
        self.previous = self.reference
        self.last_motion = time.time()
        self.early_move = None
        self.last = None

    def confirm(self, result):
        # The result's frame shows the board as expected (plus result.move): it becomes the new reference
        self.reference = result.top_down

    def step(self, already_changed=()):
        """
        One frame. The game board must show the position the reference frame shows, plus the moves
        played but not seen yet (the robot's). already_changed: the squares of those moves, they must have changed
        """
        frame, top_down, settled_for = self.look()
        result = Result(frame=frame, top_down=top_down, changes=square_changes(self.reference, top_down))
        if settled_for >= 0:
            result.settled, result.settled_for = True, settled_for
            result.probs = self.recognizer.predict(self.square_images(frame))
            match = match_move(self.board, result.changes, result.probs, already_changed)
            result.move, result.wrong, result.expected = match.move, match.wrong, match.expected
        self.last = result
        return result

    def report(self, result):
        # Warn about what looks wrong if the board stays settled like this for a while, once per problem
        if result.wrong and result.settled_for > config.REPORT_SECONDS and result.wrong != self.reported:
            log.warning("Check the board: %s", describe(result))
            self.reported = result.wrong

    def wait_for_move(self, stop=lambda: False):
        # Watch until a legal move is played on the board (returned, not pushed), or until stop() says to give up (None)
        self.reported = None
        while not stop():
            if self.early_move:
                move, self.early_move = self.early_move, None
                return move  # already seen together with the robot's move
            result = self.step()
            if result.move:
                self.confirm(result)
                return result.move
            if result.settled and not result.wrong:
                self.confirm(result)  # nothing moved: a fresh reference, so slow light changes do not add up
            self.report(result)
        return None

    def wait_for_robot_move(self):
        """
        The last move on the game board was played by the robot but not seen yet: watch until the board shows it.
        If we already replied on top of it, before the board settled, our move is kept for the next wait_for_move()
        """
        before = self.board.copy()
        move = before.pop()
        touched = touched_squares(before, move)
        self.reported = None
        while True:
            result = self.step(touched)
            if result.settled and not result.wrong:
                self.confirm(result)
                self.early_move = result.move
                return
            self.report(result)
