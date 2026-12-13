"""
Watches the board with the top camera: our color before a game, the moves during it.

Each step() looks at the camera frames since the last one:
1. average the frames since nothing moved, against the camera noise, and mask the pieces by color on the
   average. A frame whose brightness differs from the average means something is moving: it starts over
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
When the board looks wrong for a while it says so on the status line, then puts back the status it found.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field

import chess
import numpy as np

from chessbot import config, status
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
    image: object = None  # the denoised shrunk frame the detection masks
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


class Average:
    """
    Average of the frames since nothing moved, of the last DENOISE_SECONDS at most.
    The camera noise flips the pixels near the edges of the color ranges from frame to frame: averaging n frames
    divides it by the square root of n, and blurs nothing as long as nothing moves
    """

    def __init__(self):
        self.frames = deque()  # (time, frame)
        self.sum = None  # of the frames, float32: exact for whole values

    def reset(self):
        self.frames.clear()
        self.sum = None

    def add(self, frame, now):
        if self.sum is None:
            self.sum = np.zeros(frame.shape, np.float32)
        self.frames.append((now, frame))
        self.sum += frame
        while self.frames[0][0] < now - config.DENOISE_SECONDS:
            self.sum -= self.frames.popleft()[1]

    def mean(self):
        return np.round(self.sum / len(self.frames)).astype(np.uint8)


class Vision:

    def __init__(self, board, camera, model_file=config.MODEL_FILE):
        self.board = board
        self.camera = camera
        self.recognizer = PieceRecognizer(model_file)
        self.calibration = load_calibration()
        self.side_reader = None  # made with the detector
        self.human_side = chess.WHITE  # set by wait_for_my_color()
        self.sides = None  # last sides reading
        self.detector = None  # made on the first frame, it needs its size
        self.reference = None  # masks of the last settled frame that matched the board
        self.average = Average()  # shrunk frames since nothing moved
        self.still = None  # gray copy of their average, for motion
        self.last_motion = time.time()
        self.moving = True  # something moved within SETTLE_SECONDS, for the logs
        self.next_step = 0  # time of the next step
        self.reported = None  # last reported squares, to report once
        self.waiting = ""  # status line to put back once the board looks right again
        self.early_move = None  # our move, if played before the robot's move was confirmed
        self.last = None  # last result

    def in_game(self, by_square):
        # Rename top-down squares to game squares
        return {game_square(sq, self.human_side): x for sq, x in by_square.items()}

    def square_images(self, frame):
        # Recognizer crops, by game square
        return self.in_game(square_images(frame, self.calibration))

    def grab(self):
        """
        Last camera frame, the denoised shrunk frame for the detection and its piece masks.
        Every new camera frame is compared with the average: if it differs, something moved and the average
        starts over from it
        """

        frames = self.camera.grab_all()
        if self.detector is None:
            self.detector = Detector(self.calibration, frames[-1].shape)
            self.side_reader = SideReader(self.detector.H)
        now = time.time()
        for frame in frames:
            small = self.detector.shrink(frame)
            if self.still is None or self.detector.is_moving(self.still, self.detector.gray(small)):
                self.average.reset()
                self.last_motion = now
            self.average.add(small, now)
            image = self.average.mean()
            self.still = self.detector.gray(image)
        return frames[-1], image, self.detector.masks(image)

    def look(self):
        # Next step at VISION_FPS: last camera frame, denoised shrunk frame, masks and seconds settled (negative if not yet)
        time.sleep(max(0, self.next_step - time.time()))
        self.next_step = time.time() + 1 / config.VISION_FPS

        frame, image, masks = self.grab()
        settled_for = time.time() - self.last_motion - config.SETTLE_SECONDS
        if self.moving != (settled_for < 0):
            self.moving = settled_for < 0
            log.debug("Something is moving on the board" if self.moving else "The board settled")
        return frame, image, masks, settled_for

    def wait_for_my_color(self):
        """
        Before a game, wait until the colors of the two sides can be read. Returns the human's color
        """
        reported = False
        while True:
            _, _, masks, settled_for = self.look()
            if settled_for < 0:
                continue
            self.sides = self.side_reader.read(masks)
            log.debug("Sides score %+.2f, threshold %.2f", self.sides.score, config.SIDES_THRESHOLD)
            if self.sides.human is not None:
                self.human_side = self.sides.human
                log.info("Read %s on your side, %s on the robot's (score %+.2f)",
                         chess.COLOR_NAMES[self.human_side], chess.COLOR_NAMES[not self.human_side], self.sides.score)
                return self.human_side
            if settled_for > config.REPORT_SECONDS and not reported:
                status.say("Cannot tell the colors apart: set up the pieces for a new game, white on one side and black on the other", logging.WARNING)
                reported = True

    def start(self):
        # Start watching, the current frame becomes the reference
        _, _, self.reference = self.grab()
        self.last_motion = time.time()
        self.early_move = None
        self.last = None
        log.info("Watching the board for moves, %s on your side", chess.COLOR_NAMES[self.human_side])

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
        # Warn once if the board stays wrong for a while, put the status back once it looks right
        if result.wrong and result.settled_for > config.REPORT_SECONDS and result.wrong != self.reported:
            status.say(f"Check the board: {describe(result)}", logging.WARNING)
            self.reported = result.wrong
        elif self.reported and result.settled and not result.wrong:
            log.info("The board looks right again")
            status.say(self.waiting)
            self.reported = None

    def wait_for_move(self, stop=lambda: False):
        # Return the next legal move (not pushed), None if stop() is true
        self.reported, self.waiting = None, status.text
        while not stop():
            if self.early_move:
                move, self.early_move = self.early_move, None
                return move  # seen with the robot's move
            result = self.step()
            if result.move:
                self.confirm(result)
                log.info("Seen %s on the board", self.board.san(result.move))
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
        self.reported, self.waiting = None, status.text
        while True:
            result = self.step(unseen=1)
            if result.settled and not result.wrong:
                self.confirm(result)
                self.early_move = result.move
                log.info("Seen the robot's move on the board")
                if result.move:
                    log.info("Seen your reply %s with it", self.board.san(result.move))
                return
            self.report(result)
