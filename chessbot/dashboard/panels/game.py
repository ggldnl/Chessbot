"""
Game tab: the board as python-chess sees it with the clocks, the button that starts a game, and the camera
streams with what the vision sees:
- top, wrist: the cameras
- detections: the last frame the vision looked at, with the pieces YOLO found
- top-down: the same frame seen from above, with the piece recognized on each square

Boards are shown from the human's side.
"""

import chess
from flask import jsonify

from chessbot.dashboard.panels import Panel
from chessbot.vision.board import draw_squares
from chessbot.vision.recognition.recognizer import draw_pieces

TOP_DOWN_MARGIN = 32  # pixels of the top-down stream around the board


class GamePanel(Panel):

    name = "game"

    def __init__(self, game, top_camera, wrist_camera):
        # game: the GameRunner of main.py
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

    def human_side(self):
        # The color on the human's side, as the vision of the last game read it
        return self.game.vision.human_side if self.game.vision is not None else chess.WHITE

    def last_result(self):
        return self.game.vision.last if self.game.vision is not None else None

    def state(self):
        board = self.game.board.snapshot()
        state = {
            "running": self.game.running(),
            "orientation": chess.COLOR_NAMES[self.human_side()],  # color at the bottom of the board
            "fen": board.fen(),
            "turn": chess.COLOR_NAMES[board.turn],
            "last_move": board.peek().uci() if board.move_stack else None,
            "moves": board.root().variation_san(board.move_stack),  # "1. e4 e5 2. Nf3"
            "clocks": self.game.lichess.clocks if self.game.lichess is not None else None,  # {"white": s, "black": s, "running", "at"}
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
        if self.wrist_camera is not None:
            feeds["wrist"] = (self.wrist_camera.latest, None)
        if self.game.vision is not None:
            feeds["detections"] = (self.last_result, self.detections_image)
            feeds["top-down"] = (self.last_result, self.top_down_image)
        return feeds

    def detections_image(self, result):
        return self.game.vision.recognizer.draw_detections(result.frame, result.detections)

    def top_down_image(self, result):
        # The frame seen from above, with the grid, the square names and the piece recognized on each square
        human_side = self.human_side()
        view = self.game.vision.calibration.top_down(result.frame, TOP_DOWN_MARGIN)
        view = draw_squares(view, TOP_DOWN_MARGIN, human_side)
        return draw_pieces(view, result.probs, TOP_DOWN_MARGIN, human_side, result.wrong)
