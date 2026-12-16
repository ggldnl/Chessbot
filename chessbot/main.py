"""
Plays Lichess games on a physical board.

We play the color set up on our side of the board.
- Our turn: the camera waits for our move and sends it to Lichess
- Opponent's turn: the move comes from Lichess and the robot plays it

Dashboard on http://<pi address>:8000, settings in config.py.

With --collect, no game: the dashboard collects the frames to train the piece detector (see vision/recognition/).

Usage:
    python -m chessbot.main
    python -m chessbot.main --collect
"""

import argparse
import collections
import logging
import time

import chess

from chessbot import config
from chessbot.dashboard.dashboard import Dashboard
from chessbot.game.board import GameBoard
from chessbot.game.lichess import Lichess
from chessbot.manipulation.manipulator import Manipulator
from chessbot.vision.calibration.calibration import Calibration
from chessbot.vision.camera import Camera
from chessbot.vision.recognition.collect import Collector
from chessbot.vision.vision import Vision

log = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class LogLines(logging.Handler):
    # Keeps the latest log lines, each with an increasing id, for the dashboard

    def __init__(self, size=config.DASHBOARD_LOG_LINES):
        super().__init__()
        self.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%H:%M:%S"))
        self.lines = collections.deque(maxlen=size)
        self.next_id = 0

    def emit(self, record):
        # Runs with the handler lock held
        self.lines.append({"id": self.next_id, "level": record.levelname, "text": self.format(record)})
        self.next_id += 1

    def after(self, line_id):
        # Lines newer than line_id, all of them if the program restarted
        with self.lock:
            if line_id >= self.next_id:
                line_id = -1
            return [line for line in self.lines if line["id"] > line_id]


def setup_logging(level=config.LOG_LEVEL):
    """
    Every module logs with logging.getLogger(__name__): the lines go to the terminal and are kept for the
    dashboard by the handler returned
    """

    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # no log line per dashboard request
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    lines = LogLines()
    logging.getLogger().addHandler(lines)
    return lines


def game_loop(board, lichess, vision, manipulator, dashboard):
    """
    Plays one game, from looking for an opponent to the end.
    """

    log.info("Press the button to look for a game")
    input("Press the button to look for a game...")
    board.reset()
    log.info("Waiting for you to set up the pieces for a new game: the color on your side is the one you play")
    my_color = vision.wait_for_my_color()
    color_name = chess.COLOR_NAMES[my_color]

    if config.OPPONENT == "computer":
        log.info(f"You play {color_name}: challenging the Lichess computer, level {config.COMPUTER_LEVEL}...")
    else:
        log.info(f"You play {color_name}: looking for an opponent on Lichess...")
    if not lichess.start_game(my_color):
        log.warning("Lichess refused the game. Press the button to try again")
        return
    vision.start()

    while not lichess.game_over():

        if board.turn == my_color:
            # Our turn: wait for our move on the board and send it
            log.info(f"Your turn ({color_name}): play your move on the board")
            move = vision.wait_for_move(stop=lichess.game_over)
            if move is None:
                break  # game ended while we were thinking
            log.info("You played %s, sending it to Lichess", board.san(move))
            lichess.make_move(move)
            board.push(move)

        else:
            # Opponent's turn: get their move, the arm plays it, the camera checks it
            log.info("Opponent's turn: waiting for their move on Lichess")
            move = lichess.wait_for_opponent_move()
            if move is None:
                break  # game ended while they were thinking
            log.info("Opponent played %s", board.san(move))
            manipulator.play(move)  # says what the robot is doing
            board.push(move)
            vision.wait_for_robot_move()

    log.info("Game over after %d moves: %s. Press the button for a new game", len(board.move_stack), lichess.status)


def collect(log_lines):
    """
    Only the top camera and the dashboard, to collect the training frames of the piece detector
    """

    top_camera = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION)
    collector = Collector(top_camera, Calibration.load())
    dashboard = Dashboard(top_camera=top_camera, logs=log_lines, collector=collector)
    dashboard.start()
    log.info("Collecting training frames: set up the layouts shown on the dashboard")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopped by the user")
    finally:
        top_camera.close()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true", help="collect training frames for the piece detector, no game")
    args = parser.parse_args()

    log_lines = setup_logging()
    if args.collect:
        collect(log_lines)
        return

    # Only the game loop changes it
    board = GameBoard()

    # Also checks the settings
    lichess = Lichess(
        board,
        opponent=config.OPPONENT,
        minutes=config.GAME_MINUTES,
        increment=config.GAME_INCREMENT,
        rated=config.GAME_RATED,
        computer_level=config.COMPUTER_LEVEL,
    )

    # Player color, motion and piece recognition
    top_camera = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION)
    vision = Vision(board, top_camera)

    # Arm and wrist camera
    wrist_camera = Camera(config.WRIST_CAMERA_INDEX, config.WRIST_CAMERA_ROTATION) if config.WRIST_CAMERA_INDEX is not None else None
    manipulator = Manipulator(board, wrist_camera)

    # Runs in its own thread
    dashboard = Dashboard(board, top_camera, vision, wrist_camera, game=lichess, logs=log_lines)
    dashboard.start()

    try:
        while True:
            game_loop(board, lichess, vision, manipulator, dashboard)
    except KeyboardInterrupt:
        log.info("Stopped by the user")
    except Exception:
        log.exception("Stopped by an unexpected error")
    finally:
        lichess.abandon()  # otherwise it is lost on time
        cameras = [top_camera] + ([wrist_camera] if wrist_camera else [])
        log.info(f"Releasing camera(s): {[c.index for c in cameras]}...")
        for c in cameras:
            c.close()
        log.info("Camera(s) released")


if __name__ == "__main__":
    main()
