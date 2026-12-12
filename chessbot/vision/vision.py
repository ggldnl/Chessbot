"""
Watches the board with the top camera: our color before a game, the moves during it.

Each step() looks at one frame:
1. mask the pieces by color, and compare with the previous frame's masks to see if something is moving
2. once nothing moved for SETTLE_SECONDS, compare the masks with the reference ones to see which pieces
   appeared and vanished, and recognize the pieces
3. the matcher finds the legal move that explains both

The reference is the masks of the last settled frame that matched the board, so it never has a hand in it.
Anything that is not a legal move is reported as wrong squares.

Used by the game loop:
- wait_for_my_color(): before the game, the color on the human's side
- wait_for_move(): our move
- wait_for_robot_move(): wait until the robot's move shows on the real board

The game board is only read here. The last results stay in `sides` and `last` for the dashboard.
"""

import logging
import time
from dataclasses import dataclass, field

import chess

from chessbot import config
from chessbot.vision.board import game_square
from chessbot.vision.calibration.camera_model import load_calibration
from chessbot.vision.detection.detector import Detector
from chessbot.vision.matcher import match_move
from chessbot.vision.recognition.dataset import label_of, square_images
from chessbot.vision.recognition.model import PieceRecognizer
from chessbot.vision.sides.sides import SideReader

log = logging.getLogger(__name__)


@dataclass
class Result:
    frame: object = None  # the camera image
    image: object = None  # the shrunk frame the detection masks
    masks: dict = None  # {color: mask of its pieces}
    changes: object = None  # pieces that appeared and vanished since the reference
    fit: object = None  # detection fit of the move found or of no move, only when settled
    settled: bool = False
    settled_for: float = 0  # seconds since the board settled
    probs: dict = None  # {square: {label: probability}}, only when settled
    move: chess.Move = None  # detected move, only when settled
    wrong: list = field(default_factory=list)  # squares that look wrong
    expected: chess.Board = None  # position the camera was compared with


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
        self.human_side = chess.WHITE  # set by wait_for_my_color()
        self.sides = None  # last sides reading
        self.detector = None  # made on the first frame, it needs its size
        self.reference = None  # masks of the last settled frame that matched the board
        self.previous = None  # masks of the previous frame, for motion
        self.last_motion = time.time()
        self.next_step = 0  # time of the next step
        self.reported = None  # last reported squares, to report once
        self.early_move = None  # our move, if played before the robot's move was confirmed
        self.last = None  # last result

    def in_game(self, by_square):
        # Rename top-down squares to game squares
        return {game_square(sq, self.human_side): x for sq, x in by_square.items()}

    def square_images(self, frame):
        # Recognizer crops, by game square
        return self.in_game(square_images(frame, self.calibration))

    def grab(self):
        # Camera frame, its shrunk copy for the detection and the piece masks
        frame = self.camera.grab()
        if self.detector is None:
            self.detector = Detector(self.calibration, frame.shape)
        image = self.detector.shrink(frame)
        return frame, image, self.detector.masks(image)

    def look(self):
        # Next frame at VISION_FPS, its shrunk copy, masks and seconds settled (negative if not yet)
        time.sleep(max(0, self.next_step - time.time()))
        self.next_step = time.time() + 1 / config.VISION_FPS

        frame, image, masks = self.grab()
        if self.previous is None or self.detector.is_moving(self.previous, masks):
            self.last_motion = time.time()
        self.previous = masks
        return frame, image, masks, time.time() - self.last_motion - config.SETTLE_SECONDS

    def wait_for_my_color(self):
        """
        Before a game, wait until the colors of the two sides can be read. Returns the human's color
        """
        reported = False
        while True:
            frame, _, _, settled_for = self.look()
            if settled_for < 0:
                continue
            self.sides = self.side_reader.read(frame)
            if self.sides.human is not None:
                self.human_side = self.sides.human
                log.info("%s on your side", chess.COLOR_NAMES[self.human_side].capitalize())
                return self.human_side
            if settled_for > config.REPORT_SECONDS and not reported:
                log.warning("Cannot tell the colors apart: set up the pieces for a new game, white on one side and black on the other")
                reported = True

    def start(self):
        # Start watching, the current frame becomes the reference
        _, _, self.reference = self.grab()
        self.previous = self.reference
        self.last_motion = time.time()
        self.early_move = None
        self.last = None

    def confirm(self, result):
        # The result's frame becomes the new reference
        self.reference = result.masks

    def step(self, unseen=0):
        """
        Look at one frame. unseen: how many of the last moves on the board the reference doesn't show yet (the robot's)
        """
        frame, image, masks, settled_for = self.look()
        changes = self.detector.changes(self.reference, masks, self.human_side)
        result = Result(frame=frame, image=image, masks=masks, changes=changes)
        if settled_for >= 0:

            result.settled, result.settled_for = True, settled_for

            # TODO replace yesman with proper inference
            # result.probs = self.recognizer.predict(self.square_images(frame))
            result.probs = self.recognizer.yesman(self.square_images(frame))

            match = match_move(self.board, changes, result.probs, unseen)
            result.move, result.wrong, result.expected, result.fit = match.move, match.wrong, match.expected, match.fit
        self.last = result
        return result

    def report(self, result):
        # Warn once if the board stays wrong for a while
        if result.wrong and result.settled_for > config.REPORT_SECONDS and result.wrong != self.reported:
            log.warning("Check the board: %s", describe(result))
            self.reported = result.wrong

    def wait_for_move(self, stop=lambda: False):
        # Return the next legal move (not pushed), None if stop() is true
        self.reported = None
        while not stop():
            if self.early_move:
                move, self.early_move = self.early_move, None
                return move  # seen with the robot's move
            result = self.step()
            if result.move:
                self.confirm(result)
                return result.move
            if result.settled and not result.wrong:
                self.confirm(result)  # refresh the reference against slow light changes
            self.report(result)
        return None

    def wait_for_robot_move(self):
        """
        Wait until the robot's last move shows on the board.
        If we already replied, our move is kept for the next wait_for_move()
        """
        self.reported = None
        while True:
            result = self.step(unseen=1)
            if result.settled and not result.wrong:
                self.confirm(result)
                self.early_move = result.move
                return
            self.report(result)
