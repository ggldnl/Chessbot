"""
Watches the board with the top camera: our color before a game, the moves during it.

Each step looks at the camera frames since the last one, at VISION_FPS at most:
1. motion: a frame whose brightness on the board differs from the average of the frames since nothing moved
   means something is moving (a hand, a piece, the arm), and the average starts over
2. recognition: YOLO finds the pieces in the last frame and places them on the squares (see recognition/)
3. once nothing moved for SETTLE_SECONDS, the matcher finds the legal move that explains the recognition

Anything that is not a legal move is reported as wrong squares. Recognition runs even while something moves,
for the dashboard, but only settled frames are matched: a hand over the board never makes a move.

Used by the game loop:
- wait_for_my_color(): before the game, the color on the human's side (see color/)
- start(): before the first move
- wait_for_move(): our move
- wait_for_robot_move(): wait until the robot's move shows on the real board

The game board is only read here. The last result stays in `last` for the dashboard.
When the board looks wrong for a while it says so in the logs, and again once it looks right.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import LABELS, label_of
from chessbot.vision.calibration.calibration import Calibration
from chessbot.vision.color.estimator import ColorEstimator
from chessbot.vision.matcher import match_move
from chessbot.vision.recognition.recognizer import Detector, Recognizer

log = logging.getLogger(__name__)


@dataclass
class Result:
    frame: object = None  # the camera image
    detections: list = field(default_factory=list)  # what YOLO found in it
    probs: np.ndarray = None  # 8 x 8 x 13 recognition, squares as in the calibration (see recognition/)
    settled: bool = False
    settled_for: float = 0  # seconds since the board settled
    move: chess.Move = None  # detected move, only when settled
    wrong: list = field(default_factory=list)  # game squares that look wrong, only when settled
    expected: chess.Board = None  # position the camera was compared with


def describe(result):
    # "d1 should be white queen, e4 should be white pawn"
    return ", ".join(f"{chess.square_name(sq)} should be {label_of(result.expected.piece_at(sq)).replace('_', ' ')}" for sq in result.wrong)


class Average:
    """
    Average of the frames since nothing moved, of the last DENOISE_SECONDS at most.
    Averaging n frames divides the camera noise by the square root of n, and blurs nothing as long as nothing moves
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


class Motion:
    """
    Tells when something moves on the board, from the brightness of the shrunk frames.
    Brightness, not the pieces: a hand, a piece or the arm moving changes it a lot. The change of the whole view
    (exposure) is taken out first. Only the board counts: whatever moves to play crosses it, while the player
    behind it moves all the time
    """

    def __init__(self, calibration):
        scale = config.MOTION_SCALE
        width, height = calibration.size
        self.size = (round(width * scale), round(height * scale))
        on_board = np.zeros((self.size[1], self.size[0]), np.uint8)
        cv2.fillPoly(on_board, [np.round(calibration.outline() * scale).astype(np.int32)], 1)
        self.on_board = on_board.astype(bool)
        self.square_area = self.on_board.sum() / 64  # pixels
        self.average = Average()  # gray frames since nothing moved
        self.still = None  # their average
        self.last_motion = time.time()

    def gray(self, frame):
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    def is_moving(self, gray):
        diff = gray.astype(np.int16) - self.still.astype(np.int16)
        diff -= np.int16(np.median(diff[self.on_board]))
        changed = ((np.abs(diff) > config.MOTION_LEVEL) & self.on_board).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop isolated pixels
        return changed.sum() / self.square_area > config.MOTION_AREA

    def add(self, frames, now):
        # New camera frames, oldest first
        for frame in frames:
            gray = self.gray(frame)
            if self.still is None or self.is_moving(gray):
                self.average.reset()
                self.last_motion = now
            self.average.add(gray, now)
            self.still = self.average.mean()

    def settled_for(self, now):
        # Seconds since the board settled, negative if not yet
        return now - self.last_motion - config.SETTLE_SECONDS


class Vision:

    def __init__(self, board, camera, checkpoint=config.YOLO_MODEL):
        self.board = board
        self.camera = camera
        self.calibration = Calibration.load()
        self.color = ColorEstimator(self.calibration)
        self.recognizer = Recognizer(self.calibration, Detector(checkpoint))
        self.motion = Motion(self.calibration)
        self.human_side = chess.WHITE  # set by wait_for_my_color()
        self.moving = True  # something moved within SETTLE_SECONDS, for the logs
        self.next_step = 0  # time of the next step
        self.reported = None  # last reported squares, to report once
        self.early_move = None  # our move, if played before the robot's move was confirmed
        self.last = None  # last result

    def game_probs(self, probs):
        # The 8 x 8 x 13 recognition as (64, 13), by game square
        probs = probs.reshape(64, len(LABELS))
        return probs if self.human_side == chess.WHITE else probs[::-1]

    def look(self):
        # Next step at VISION_FPS at most: the last camera frame recognized, settled or not
        time.sleep(max(0, self.next_step - time.time()))
        self.next_step = time.time() + 1 / config.VISION_FPS

        frames = self.camera.grab_all()
        self.calibration.check_size(frames[-1])
        now = time.time()
        self.motion.add(frames, now)
        settled_for = self.motion.settled_for(now)
        if self.moving != (settled_for < 0):
            self.moving = settled_for < 0
            log.debug("Something is moving on the board" if self.moving else "The board settled")

        probs, detections = self.recognizer.inference(frames[-1])
        return Result(frame=frames[-1], detections=detections, probs=probs, settled=settled_for >= 0, settled_for=max(settled_for, 0))

    def wait_for_my_color(self, stop=lambda: False):
        """
        Before a game, wait until the colors of the two sides can be read. Returns the human's color, None if
        stop() is true
        """
        reported = False
        while not stop():
            result = self.look()
            self.last = result
            if not result.settled:
                continue
            color = self.color.estimate(result.frame)
            log.debug("Sides score %+.2f, threshold %.2f", self.color.score, config.SIDES_THRESHOLD)
            if color is not None:
                self.human_side = color
                log.info("Read %s on your side, %s on the robot's (score %+.2f)",
                         chess.COLOR_NAMES[self.color.player_color], chess.COLOR_NAMES[self.color.opponent_color], self.color.score)
                return self.human_side
            if result.settled_for > config.REPORT_SECONDS and not reported:
                log.warning("Cannot tell the colors apart: set up the pieces for a new game, white on one side and black on the other")
                reported = True
        return None

    def start(self):
        self.early_move = None
        log.info("Watching the board for moves, %s on your side", chess.COLOR_NAMES[self.human_side])

    def step(self):
        # Look at one frame, and match it once the board settled
        result = self.look()
        if result.settled:
            match = match_move(self.board, self.game_probs(result.probs))
            result.move, result.wrong, result.expected = match.move, match.wrong, match.expected
        self.last = result
        return result

    def report(self, result):
        # Warn once if the board stays wrong for a while, and once it looks right again
        if result.wrong and result.settled_for > config.REPORT_SECONDS and result.wrong != self.reported:
            log.warning(f"Check the board: {describe(result)}")
            self.reported = result.wrong
        elif self.reported and result.settled and not result.wrong:
            log.info("The board looks right again")
            self.reported = None

    def wait_for_move(self, stop=lambda: False):
        # Return the next legal move (not pushed), None if stop() is true
        self.reported = None
        while not stop():
            if self.early_move:
                move, self.early_move = self.early_move, None
                return move  # seen with the robot's move
            result = self.step()
            if result.move:
                log.info("Seen %s on the board", self.board.san(result.move))
                return result.move
            self.report(result)
        return None

    def wait_for_robot_move(self, stop=lambda: False):
        """
        Wait until the robot's last move shows on the board, or stop() is true.
        If we already replied, our move is kept for the next wait_for_move()
        """
        self.reported = None
        while not stop():
            result = self.step()
            if result.settled and not result.wrong:
                self.early_move = result.move
                log.info("Seen the robot's move on the board")
                if result.move:
                    log.info("Seen your reply %s with it", self.board.san(result.move))
                return
            self.report(result)
