"""
Plays Lichess games on a physical board.

We play the color set up on our side of the board.
- Our turn: the camera waits for our move and sends it to Lichess
- Opponent's turn: the move comes from Lichess and the robot plays it

Dashboard on http://<pi address>:8000, settings in config.py.

Usage:
    python -m chessbot.main
"""

import logging

import chess

from chessbot import config, status
from chessbot.vision.camera import Camera
from chessbot.dashboard.dashboard import Dashboard
from chessbot.game.board import GameBoard
from chessbot.game.lichess import Lichess
from chessbot.manipulation.manipulator import Manipulator
from chessbot.vision.vision import Vision


log = logging.getLogger(__name__)


def setup_logging(level=config.LOG_LEVEL):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # no log line per dashboard request


def game_loop(board, lichess, vision, manipulator, dashboard):
    """
    Plays one game, from looking for an opponent to the end.
    """

    status.say("Press the button to look for a game")
    input("Press the button to look for a game...")
    board.reset()
    status.say("Waiting for you to set up the pieces for a new game: the color on your side is the one you play")
    my_color = vision.wait_for_my_color()
    color_name = chess.COLOR_NAMES[my_color]

    if config.OPPONENT == "computer":
        status.say(f"You play {color_name}: challenging the Lichess computer, level {config.COMPUTER_LEVEL}...")
    else:
        status.say(f"You play {color_name}: looking for an opponent on Lichess...")
    if not lichess.start_game(my_color):
        status.say("Lichess refused the game, see the logs. Press the button to try again", logging.WARNING)
        return
    vision.start()

    while not lichess.game_over():

        if board.turn == my_color:
            # Our turn: wait for our move on the board and send it
            status.say(f"Your turn ({color_name}): play your move on the board")
            move = vision.wait_for_move(stop=lichess.game_over)
            if move is None:
                break  # game ended while we were thinking
            log.info("You played %s, sending it to Lichess", board.san(move))
            lichess.make_move(move)
            board.push(move)

        else:
            # Opponent's turn: get their move, the arm plays it, the camera checks it
            status.say("Opponent's turn: waiting for their move on Lichess")
            move = lichess.wait_for_opponent_move()
            if move is None:
                break  # game ended while they were thinking
            log.info("Opponent played %s", board.san(move))
            manipulator.play(move)  # says what the robot is doing
            board.push(move)
            vision.wait_for_robot_move()

    log.info("Game over after %d moves: %s", len(board.move_stack), lichess.status)
    status.say(f"Game over: {lichess.status}. Press the button for a new game")


def main():

    setup_logging()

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

    # Sides, detection and recognition
    top_camera = Camera(config.TOP_CAMERA_INDEX, config.TOP_CAMERA_ROTATION)
    vision = Vision(board, top_camera)

    # Arm and wrist camera
    wrist_camera = Camera(config.WRIST_CAMERA_INDEX, config.WRIST_CAMERA_ROTATION) if config.WRIST_CAMERA_INDEX is not None else None
    manipulator = Manipulator(board, wrist_camera)

    # Runs in its own thread
    dashboard = Dashboard(board, top_camera, vision, wrist_camera, game=lichess)
    dashboard.start()

    try:
        while True:
            game_loop(board, lichess, vision, manipulator, dashboard)
    except KeyboardInterrupt:
        status.say("Stopped by the user")
    except Exception:
        log.exception("Unexpected error")
        status.say("Stopped by an unexpected error, see the logs", logging.ERROR)
    finally:
        lichess.abandon()  # otherwise it is lost on time
        cameras = [top_camera] + ([wrist_camera] if wrist_camera else [])
        log.info(f"Releasing camera(s): {[c.index for c in cameras]}...")
        for c in cameras:
            c.close()
        log.info("Camera(s) released")


if __name__ == "__main__":
    main()
