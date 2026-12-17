"""
Starts the robot: the dashboard, with everything ready on its tabs. Runs until Ctrl+C, also headless.
Open http://<pi address>:8000 from the same network.

- Game: plays Lichess games on the physical board. We play the color set up on our side of the board
  - our turn: the camera waits for our move and sends it to Lichess
  - opponent's turn: the move comes from Lichess and the robot plays it
- Board: calibration of the top camera, and the colors of the pieces
- Collect: frames to train the piece detector (see vision/recognition/)
- Arm: the arm in 3D, mirroring the real one, its calibration and its moves

Settings in config.py.

Usage:
    python -m chessbot.main
"""

import collections
import logging
import threading

import chess

from chessbot import config
from chessbot.dashboard.dashboard import Dashboard
from chessbot.dashboard.panels.arm import ArmPanel
from chessbot.dashboard.panels.board import BoardPanel
from chessbot.dashboard.panels.collect import CollectPanel
from chessbot.dashboard.panels.game import GamePanel
from chessbot.game.board import GameBoard
from chessbot.game.lichess import Lichess
from chessbot.manipulation.control import ArmControl
from chessbot.manipulation.manipulator import Manipulator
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


class GameRunner:
    """
    Plays one game at a time in a background thread, started and abandoned from the dashboard.
    The game thread is the only one that changes the game board
    """

    def __init__(self, board, top_camera, wrist_camera):
        self.board = board
        self.top_camera = top_camera
        self.manipulator = Manipulator(board, wrist_camera)
        self.lichess = None  # made at the first game, it checks the settings
        self.vision = None  # made for each game, with the board calibration saved at that time
        self.thread = None
        self.stopping = threading.Event()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.running():
            raise RuntimeError("A game is already running")
        if self.top_camera is None:
            raise RuntimeError("No top camera: the game needs it")
        if self.lichess is None:
            self.lichess = Lichess(
                self.board,
                opponent=config.OPPONENT,
                minutes=config.GAME_MINUTES,
                increment=config.GAME_INCREMENT,
                rated=config.GAME_RATED,
                computer_level=config.COMPUTER_LEVEL,
            )
        self.vision = Vision(self.board, self.top_camera)  # needs the board calibration and the piece detector
        self.stopping.clear()
        self.thread = threading.Thread(target=self.play, daemon=True)
        self.thread.start()

    def abandon(self):
        # Stop the game, aborted or resigned on Lichess
        self.stopping.set()
        if self.lichess is not None:
            self.lichess.abandon()

    def play(self):
        try:
            self.play_game()
        except Exception:
            log.exception("The game stopped on an unexpected error")

    def play_game(self):
        # One game, from looking for an opponent to the end
        board, lichess, vision = self.board, self.lichess, self.vision
        board.reset()
        log.info("Set up the pieces for a new game: the color on your side is the one you play")
        my_color = vision.wait_for_my_color(stop=self.stopping.is_set)
        if my_color is None:
            log.info("Game abandoned")
            return
        color_name = chess.COLOR_NAMES[my_color]

        if config.OPPONENT == "computer":
            log.info(f"You play {color_name}: challenging the Lichess computer, level {config.COMPUTER_LEVEL}...")
        else:
            log.info(f"You play {color_name}: looking for an opponent on Lichess...")
        if not lichess.start_game(my_color):
            log.warning("Lichess refused the game: start a new one")
            return
        if self.stopping.is_set():  # abandoned while looking for an opponent
            lichess.abandon()
            return
        vision.start()

        def stop():
            return self.stopping.is_set() or lichess.game_over()

        while not stop():

            if board.turn == my_color:
                # Our turn: wait for our move on the board and send it
                log.info(f"Your turn ({color_name}): play your move on the board")
                move = vision.wait_for_move(stop=stop)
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
                self.manipulator.play(move)  # says what the robot is doing
                board.push(move)
                vision.wait_for_robot_move(stop=stop)

        log.info("Game over after %d moves: %s", len(board.move_stack), lichess.status or "abandoned")


def open_camera(index, rotation):
    # None if there is no such camera, so that the rest still works
    if index is None:
        return None
    try:
        return Camera(index, rotation)
    except RuntimeError as error:
        log.warning("%s: its feeds are off", error)
        return None


def main():
    log_lines = setup_logging()
    top_camera = open_camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION)
    wrist_camera = open_camera(config.WRIST_CAMERA_INDEX, config.WRIST_CAMERA_ROTATION)
    game = GameRunner(GameBoard(), top_camera, wrist_camera)
    arm = ArmControl()
    try:
        arm.connect()
    except Exception as error:
        log.warning("Arm not connected (%s): connect it from the Arm tab", error)

    dashboard = Dashboard(log_lines, [
        GamePanel(game, top_camera, wrist_camera),
        BoardPanel(top_camera),
        CollectPanel(Collector(top_camera) if top_camera is not None else None, top_camera),
        ArmPanel(arm, wrist_camera),
    ])
    try:
        dashboard.run()  # until Ctrl+C
    finally:
        game.abandon()  # otherwise it is lost on time
        arm.disconnect()
        for camera in (top_camera, wrist_camera):
            if camera is not None:
                camera.close()
        log.info("Stopped")


if __name__ == "__main__":
    main()
