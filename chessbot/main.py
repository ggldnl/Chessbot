"""
Plays Lichess games on a physical board.

The game is played with the color set up on our side of the board, as the camera sees it.
- Our turn: the camera watches the board until we play a legal move, which is sent to Lichess
- Opponent's turn: their move comes from Lichess, the robot plays it on the board

A move is accepted only if the squares that changed and the recognized pieces both match it.

The dashboard starts with the program: open http://<pi address>:8000 to follow the game.
The Lichess token and everything else that could be customized are in config.py.

Usage:
    python -m chessbot.main
"""

import logging

from chessbot import config
from chessbot.vision.camera import Camera
from chessbot.dashboard.dashboard import Dashboard
from chessbot.game.board import GameBoard
from chessbot.game.lichess import Lichess
from chessbot.manipulation.manipulator import Manipulator
from chessbot.vision.vision import Vision


log = logging.getLogger(__name__)


def setup_logging(level=config.LOG_LEVEL):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # no log line for every dashboard request


def game_loop(board, lichess, vision, manipulator, dashboard):
    """
    Handles a single game, from looking for an opponent to termination.
    We move, then the opponent moves (or the other way around), until the game ends.
    """

    input("Press the button to look for a game...")
    board.reset()
    dashboard.status = "Set up the pieces: the color on your side is the one you play"
    my_color = vision.wait_for_my_color()

    dashboard.status = "Looking for an opponent..."
    if not lichess.start_game(my_color):
        dashboard.status = "Lichess refused the game, see the logs. Press the button to try again"
        return
    vision.start()

    while not lichess.game_over():

        if board.turn == my_color:
            # Our turn: the camera watches the board until we play a move, then it is sent to Lichess
            dashboard.status = "Your turn"
            move = vision.wait_for_move(stop=lichess.game_over)
            if move is None:
                break  # the game ended while we were thinking (the opponent resigned, our time ran out, ...)
            log.info("You played %s", board.san(move))
            lichess.make_move(move)
            board.push(move)

        else:
            # Opponent's turn: wait for their move, the arm plays it, the camera checks it was played right
            dashboard.status = "Opponent's turn"
            move = lichess.wait_for_opponent_move()
            if move is None:
                break  # the game ended while they were thinking
            log.info("Opponent played %s", board.san(move))
            dashboard.status = f"Robot playing {board.san(move)}"
            manipulator.play(move)
            board.push(move)
            vision.wait_for_robot_move()

    log.info("Game over: %s", lichess.status)
    dashboard.status = f"Game over: {lichess.status}. Press the button for a new game"


def main():

    setup_logging()

    # Single source of truth: the game loop changes it, every other block only reads it
    board = GameBoard()

    # Connection to Lichess, the settings are checked here
    lichess = Lichess(
        board,
        opponent=config.OPPONENT,
        minutes=config.GAME_MINUTES,
        increment=config.GAME_INCREMENT,
        rated=config.GAME_RATED,
        computer_level=config.COMPUTER_LEVEL,
    )

    # Vision = sides (which color is on our side) + detection (has something changed on the board) + recognition (which piece is on each square)
    top_camera = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION)
    vision = Vision(board, top_camera)

    # The arm, with wrist camera looking at the gripper
    wrist_camera = Camera(config.WRIST_CAMERA_INDEX, config.WRIST_CAMERA_ROTATION) if config.WRIST_CAMERA_INDEX is not None else None
    manipulator = Manipulator(board, wrist_camera)

    # Reads from all the blocks on its own, in a background thread
    dashboard = Dashboard(board, top_camera, vision, wrist_camera, game=lichess)
    dashboard.start()
    dashboard.status = "Press the button to look for a game"

    try:
        while True:
            game_loop(board, lichess, vision, manipulator, dashboard)
    except KeyboardInterrupt:
        log.info("Interrupted by user")
    except Exception:
        log.exception("Unexpected error")
    finally:
        lichess.abandon()  # a game left running would be lost on time
        cameras = [top_camera] + ([wrist_camera] if wrist_camera else [])
        log.info(f"Releasing camera(s): {[c.index for c in cameras]}...")
        for c in cameras:
            c.close()
        log.info("Camera(s) released")


if __name__ == "__main__":
    main()
