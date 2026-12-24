"""
The Recognition tab, where you see what the piece detector sees, and train it.

- the stream is the top camera with the pieces YOLO finds. During a game it shows what the vision is looking at. Without
  a game we run the recognition just for this, as long as someone is watching. The Game tab has a small preview of it
- the board shows which piece we recognized on each square (see Recognizer.place)
- the Train button trains a new model on the frames of the Collect tab

The board is turned like the camera image, with the robot's side at the bottom, so it's easy to compare the two.
"""

import chess
from flask import jsonify

from chessbot import config
from chessbot.dashboard.panels import Panel
from chessbot.dashboard.symbols import draw_piece
from chessbot.vision.board import LABELS, game_square, piece_of
from chessbot.vision.recognition.recognizer import draw_detections


class RecognitionPanel(Panel):

    name = "recognition"

    def __init__(self, game, live, trainer):
        # game is the GameRunner of main.py
        self.game = game
        self.live = live
        self.trainer = trainer

    def routes(self, blueprint):
        blueprint.post("/train")(self.train)
        blueprint.post("/stop")(self.stop)

    def train(self):
        if self.game.running():
            raise RuntimeError("A game is running: train after it")
        self.trainer.start()
        return jsonify(self.state())

    def stop(self):
        self.trainer.stop()
        return jsonify(self.state())

    def squares(self, result):
        # For each square where we saw something, the most likely piece and how sure we are
        squares = {}
        for square, probs in enumerate(result.probs.reshape(64, len(LABELS))):
            best = 1 + int(probs[1:].argmax())  # we ignore "empty", because we want to show the doubtful pieces too
            if probs[best] > 0:
                name = chess.square_name(game_square(square, self.game.human_side()))
                squares[name] = {"piece": piece_of(LABELS[best]).symbol(), "confidence": float(probs[best])}
        return squares

    def state(self):
        playing = self.game.running()
        result = self.game.vision.last if playing else self.live.last
        return {
            "trained": self.live.trained(),
            "problem": None if playing else self.live.missing() or self.live.error,
            "playing": playing,
            "orientation": chess.COLOR_NAMES[not self.game.human_side()],  # which color is at the bottom of the board: the robot's
            "squares": self.squares(result) if result is not None else None,  # None if we have no result yet
            "wrong": [chess.square_name(sq) for sq in result.wrong] if result is not None else [],
            "sure": config.SURE_CONFIDENCE,
            "training": self.trainer.state(),
        }

    def feeds(self):
        if not self.game.running() and self.live.missing():
            return {}
        return {"recognition": (self.last_result, self.detections_image)}

    def last_result(self):
        return self.game.vision.last if self.game.running() else self.live.latest()

    def detections_image(self, result):
        return draw_detections(result.frame, result.detections, result.crop, draw_piece)
