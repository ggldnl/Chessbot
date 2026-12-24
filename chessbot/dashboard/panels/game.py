"""
The Game tab. It shows the board as python-chess knows it, the clocks, the button to start a game and these streams:
- top, wrist: the two cameras
- top-down: the top camera as if it looked from straight above, thanks to the calibration
There is also a small preview of the recognition, but that comes from the Recognition tab.

The boards are shown from the human's side.
"""

import chess
from flask import jsonify

from chessbot.dashboard.panels import Panel
from chessbot.vision.calibration.calibration import Calibration


class GamePanel(Panel):

    name = "game"

    def __init__(self, game, top_camera, wrist_camera):
        # game is the GameRunner of main.py
        self.game = game
        self.top_camera = top_camera
        self.wrist_camera = wrist_camera

    def routes(self, blueprint):
        blueprint.post("/start")(self.start)
        blueprint.post("/abandon")(self.abandon)

    def start(self):
        self.game.start()
        return jsonify(self.state())

    def abandon(self):
        self.game.abandon()
        return jsonify(self.state())

    def last_result(self):
        return self.game.vision.last if self.game.vision is not None else None

    def state(self):
        board = self.game.board.snapshot()
        state = {
            "running": self.game.running(),
            "orientation": chess.COLOR_NAMES[self.game.human_side()],  # which color is at the bottom of the board
            "fen": board.fen(),
            "turn": chess.COLOR_NAMES[board.turn],
            "last_move": board.peek().uci() if board.move_stack else None,
            "moves": board.root().variation_san(board.move_stack),  # "1. e4 e5 2. Nf3"
            "clocks": self.game.lichess.clocks if self.game.lichess is not None else None,  # seconds left for "white" and "black", if they are "running", and "at" what time we read them
        }
        result = self.last_result()
        if result is not None:
            state["vision"] = {
                "settled": result.settled,
                "move": result.move.uci() if result.move else None,
                "wrong": [chess.square_name(sq) for sq in result.wrong],
            }
        return state

    def feeds(self):
        feeds = {}
        if self.top_camera is not None:
            feeds["top"] = (self.top_camera.latest, None)
            if Calibration.current() is not None:
                feeds["top-down"] = (self.top_camera.latest, self.top_down_image)
        if self.wrist_camera is not None:
            feeds["wrist"] = (self.wrist_camera.latest, None)
        return feeds

    def top_down_image(self, frame):
        calibration = Calibration.current()
        return calibration.top_down_frame(frame) if calibration is not None else frame
