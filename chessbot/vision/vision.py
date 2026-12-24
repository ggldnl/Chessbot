"""
Watches the board with the top camera. Before a game it reads which color we play, then it looks for the moves.

At each step (at most VISION_FPS times per second) we take the frames that arrived since the last one, and:
1. check if something is moving, like a hand, a piece or the arm. We compare the brightness of the board with its
   average since things were last still. If it changed, something moved and the average starts over
2. let YOLO find the pieces in the last frame, and place them on the squares (see recognition/)
3. once the board has been still for SETTLE_SECONDS, look for the legal move that explains what we see

If no legal move explains it, we report the squares that look wrong. Step 2 also runs while something is moving, since
the dashboard shows it, but we never look for a move until the board is still. This way a hand over the board can't be
mistaken for a move.

The game loop uses these:
- wait_for_my_color(): before the game, find out which color is on the human's side (see color/)
- start(): call it before the first move
- wait_for_move(): wait for our move
- wait_for_robot_move(): wait until we can see the robot's move on the real board

We only read the game board here, we never change it. The last result is kept in `last` for the dashboard.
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
    frame: object = None  # the image from the camera
    crop: tuple = None  # the part of the image YOLO looked at, as x0, y0, x1, y1
    detections: list = field(default_factory=list)  # what YOLO found in it
    probs: np.ndarray = None  # the 8 x 8 x 13 matrix from the recognizer, with the squares named as in the calibration
    settled: bool = False
    settled_for: float = 0  # seconds since the board settled
    move: chess.Move = None  # the move we found, only when settled
    wrong: list = field(default_factory=list)  # the squares of the game that look wrong, only when settled
    expected: chess.Board = None  # the position we compared the camera with


def describe(result):
    # Says what is wrong in words, like "d1 should be white queen, e4 should be white pawn"
    return ", ".join(f"{chess.square_name(sq)} should be {label_of(result.expected.piece_at(sq)).replace('_', ' ')}" for sq in result.wrong)


class Average:
    """
    Average of the frames taken while the board is still, going back DENOISE_SECONDS at most.
    With n frames the camera noise gets sqrt(n) times smaller, and nothing gets blurred because nothing is moving
    """

    def __init__(self):
        self.frames = deque()  # (time, frame)
        self.sum = None  # sum of the frames. Pixels are whole numbers, so float32 doesn't lose anything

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
    Tells if something is moving on the board.
    We don't need to know what it is: a hand, a piece or the arm all change the brightness a lot, so we look at that,
    on frames made smaller. If the whole image gets brighter or darker it's just the camera adjusting its exposure, so
    we remove that first. We only look at the board, because the player sitting behind it moves all the time
    """

    def __init__(self, calibration):
        scale = config.MOTION_SCALE
        width, height = calibration.size
        self.size = (round(width * scale), round(height * scale))
        on_board = np.zeros((self.size[1], self.size[0]), np.uint8)
        cv2.fillPoly(on_board, [np.round(calibration.outline() * scale).astype(np.int32)], 1)
        self.on_board = on_board.astype(bool)
        self.square_area = self.on_board.sum() / 64  # in pixels
        self.average = Average()  # of the gray frames, since things were last still
        self.still = None  # what the board looks like when nothing moves
        self.last_motion = time.time()

    def gray(self, frame):
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    def is_moving(self, gray):
        diff = gray.astype(np.int16) - self.still.astype(np.int16)
        diff -= np.int16(np.median(diff[self.on_board]))
        changed = ((np.abs(diff) > config.MOTION_LEVEL) & self.on_board).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # get rid of isolated pixels
        return changed.sum() / self.square_area > config.MOTION_AREA

    def add(self, frames, now):
        # Takes the new camera frames, oldest first
        for frame in frames:
            gray = self.gray(frame)
            if self.still is None or self.is_moving(gray):
                self.average.reset()
                self.last_motion = now
            self.average.add(gray, now)
            self.still = self.average.mean()

    def settled_for(self, now):
        # How many seconds ago the board settled, negative if it hasn't yet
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
        self.moving = True  # True until the board settles, we only use it for the logs
        self.next_step = 0  # when the next step can start
        self.reported = None  # the squares we last complained about, so we don't repeat ourselves
        self.early_move = None  # our move, if we played it before the camera confirmed the robot's
        self.last = None  # the last result

    def game_probs(self, probs):
        # Turns the 8 x 8 x 13 matrix into a (64, 13) one, with the squares named as in the game
        probs = probs.reshape(64, len(LABELS))
        return probs if self.human_side == chess.WHITE else probs[::-1]

    def look(self):
        # Look at the board once, whether it's settled or not. Waits if needed, to stay within VISION_FPS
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
        return Result(frame=frames[-1], crop=self.recognizer.region, detections=detections, probs=probs, settled=settled_for >= 0, settled_for=max(settled_for, 0))

    def wait_for_my_color(self, stop=lambda: False):
        """
        Before a game, wait until we can tell which color is on each side. Returns the human's color, or None if
        stop() becomes true first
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
        # Look at the board, and if it's settled see if a move was played
        result = self.look()
        if result.settled:
            match = match_move(self.board, self.game_probs(result.probs))
            result.move, result.wrong, result.expected = match.move, match.wrong, match.expected
        self.last = result
        return result

    def report(self, result):
        # If the board looks wrong for a while say so, just once, and say when it looks right again
        if result.wrong and result.settled_for > config.REPORT_SECONDS and result.wrong != self.reported:
            log.warning(f"Check the board: {describe(result)}")
            self.reported = result.wrong
        elif self.reported and result.settled and not result.wrong:
            log.info("The board looks right again")
            self.reported = None

    def wait_for_move(self, stop=lambda: False):
        # Wait for the next legal move and return it, or None if stop() becomes true. It's up to the caller to push it
        self.reported = None
        while not stop():
            if self.early_move:
                move, self.early_move = self.early_move, None
                return move  # we had already seen it together with the robot's move
            result = self.step()
            if result.move:
                log.info("Seen %s on the board", self.board.san(result.move))
                return result.move
            self.report(result)
        return None

    def wait_for_robot_move(self, stop=lambda: False):
        """
        Wait until we can see the robot's last move on the board, or until stop() becomes true.
        If we were so quick that we already replied, our move is kept for the next wait_for_move()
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
