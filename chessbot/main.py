"""
Starts the robot. Everything is controlled from the dashboard, so this can also run headless: open
http://<pi address>:8000 from the same network, and press Ctrl+C here to stop.

The dashboard has these tabs:
- Game: play a Lichess game on the physical board, with the color you set up on your side
  - on our turn, the camera waits for our move and we send it to Lichess
  - on the opponent's turn, Lichess gives us the move and the robot plays it
- Board: calibrate the top camera and check the colors of the pieces
- Collect: take the pictures the piece detector is trained on (see vision/recognition/)
- Recognition: see which pieces the detector recognizes on the live camera, and train it
- Arm: a 3D view that follows the real arm, plus its calibration and its moves

All the settings are in config.py.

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
from chessbot.dashboard.panels.recognition import RecognitionPanel
from chessbot.game.board import GameBoard
from chessbot.game.lichess import Lichess
from chessbot.manipulation.control import ArmControl
from chessbot.manipulation.manipulator import Manipulator
from chessbot.vision.camera import Camera
from chessbot.vision.recognition.collect import Collector
from chessbot.vision.recognition.live import LiveRecognition
from chessbot.vision.recognition.trainer import Trainer
from chessbot.vision.vision import Vision

log = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class LogLines(logging.Handler):
    # Remembers the latest log lines so the dashboard can show them. Each one gets an increasing id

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
        # The lines newer than line_id. If the program restarted the ids start over, so we send everything
        with self.lock:
            if line_id >= self.next_id:
                line_id = -1
            return [line for line in self.lines if line["id"] > line_id]


def setup_logging(level=config.LOG_LEVEL):
    """
    Set up the logs for the whole program. Modules just use logging.getLogger(__name__): their lines are printed
    in the terminal, and the handler we return keeps them for the dashboard
    """

    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # or we would get a line for every dashboard request
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    lines = LogLines()
    logging.getLogger().addHandler(lines)
    return lines


class GameRunner:
    """
    Plays one game at a time in a background thread. The dashboard starts and abandons the games, but only the
    game thread is allowed to change the game board
    """

    def __init__(self, board, top_camera, wrist_camera, trainer):
        self.board = board
        self.top_camera = top_camera
        self.trainer = trainer
        self.manipulator = Manipulator(board, wrist_camera)
        self.lichess = None  # created with the first game, since it complains if the settings are wrong
        self.vision = None  # created again for each game, so it always uses the latest calibration
        self.thread = None
        self.stopping = threading.Event()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def human_side(self):
        # The color the camera saw on the human's side in the last game, white if there wasn't one yet
        return self.vision.human_side if self.vision is not None else chess.WHITE

    def start(self):
        if self.running():
            raise RuntimeError("A game is already running")
        if self.trainer.running():
            raise RuntimeError("The piece detector is training, which slows the vision down: wait for it or stop it")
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
        self.vision = Vision(self.board, self.top_camera)  # fails if the board is not calibrated or the detector is not trained
        self.stopping.clear()
        self.thread = threading.Thread(target=self.play, daemon=True)
        self.thread.start()

    def abandon(self):
        # Stop the game. On Lichess it is aborted, or resigned if it's too late for that
        self.stopping.set()
        if self.lichess is not None:
            self.lichess.abandon()

    def play(self):
        try:
            self.play_game()
        except Exception:
            log.exception("The game stopped on an unexpected error")

    def play_game(self):
        # Play a whole game, from setting up the pieces to the end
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
        if self.stopping.is_set():  # someone pressed Abandon while we were looking for an opponent
            lichess.abandon()
            return
        vision.start()

        def stop():
            return self.stopping.is_set() or lichess.game_over()

        while not stop():

            if board.turn == my_color:
                # It's our turn, so wait for our move on the board and send it
                log.info(f"Your turn ({color_name}): play your move on the board")
                move = vision.wait_for_move(stop=stop)
                if move is None:
                    break  # game ended while we were thinking
                log.info("You played %s, sending it to Lichess", board.san(move))
                lichess.make_move(move)
                board.push(move)

            else:
                # It's the opponent's turn: get their move, let the arm play it and check with the camera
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
    # If the camera isn't there we return None, so everything else can still work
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
    trainer = Trainer()
    game = GameRunner(GameBoard(), top_camera, wrist_camera, trainer)
    arm = ArmControl()
    try:
        arm.connect()
    except Exception as error:
        log.warning("Arm not connected (%s): connect it from the Arm tab", error)

    dashboard = Dashboard(log_lines, [
        GamePanel(game, top_camera, wrist_camera),
        BoardPanel(top_camera),
        CollectPanel(Collector(top_camera) if top_camera is not None else None, top_camera),
        RecognitionPanel(game, LiveRecognition(top_camera), trainer),
        ArmPanel(arm, wrist_camera),
    ])
    try:
        dashboard.run()  # until Ctrl+C
    finally:
        game.abandon()  # or we would lose it on time
        trainer.stop()
        arm.disconnect()
        for camera in (top_camera, wrist_camera):
            if camera is not None:
                camera.close()
        log.info("Stopped")


if __name__ == "__main__":
    main()
