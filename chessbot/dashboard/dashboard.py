"""
Web dashboard with the game, the camera streams, the collection of training frames and the logs.

It reads from the other blocks by itself in the Flask thread, the log lines from the handler main.py gives it.
Every block is optional.
Boards are shown from the human's side. Images are shown as they come, from the robot's side, never rotated.

Streams:
- top: the top camera
- wrist: the wrist camera
- detections: the last frame the vision looked at, with the pieces YOLO found
- top-down: the same frame seen from above, with the piece recognized on each square
- masks: the pixels the color estimator takes for white and black pieces, live from the top camera
- collect: the layout to set up for the training frames, live from the top camera

The page polls /state and shows the streams as MJPEG.
Open http://<pi address>:8000 from the same network.
"""

import logging
import socket
import threading
import time

import chess
import cv2
from flask import Flask, Response, abort, jsonify, request

from chessbot import config
from chessbot.vision.board import draw_squares
from chessbot.vision.recognition.recognizer import draw_pieces

log = logging.getLogger(__name__)

TOP_DOWN_MARGIN = 32  # pixels of the top-down stream around the board


def game_state(board, clocks):
    # clocks: {"white": seconds, "black": seconds, "running": bool, "at": time} or None
    return {
        "fen": board.fen(),
        "turn": chess.COLOR_NAMES[board.turn],
        "last_move": board.peek().uci() if board.move_stack else None,
        "moves": board.root().variation_san(board.move_stack),  # "1. e4 e5 2. Nf3"
        "clocks": clocks,
    }


def vision_state(result):
    return {
        "settled": result.settled,
        "move": result.move.uci() if result.move else None,
        "wrong": [chess.square_name(sq) for sq in result.wrong],
    }


class Dashboard:

    def __init__(self, board=None, top_camera=None, vision=None, wrist_camera=None, game=None, logs=None, collector=None, port=config.DASHBOARD_PORT):
        # board: a GameBoard, game: the Lichess client (for the clocks), logs: the handler keeping the log lines,
        # collector: collects the training frames of the piece detector
        self.board = board
        self.top_camera = top_camera
        self.vision = vision
        self.wrist_camera = wrist_camera
        self.game = game
        self.logs = logs
        self.collector = collector
        self.port = port

        self.app = Flask(__name__, static_folder="static", static_url_path="")
        self.app.add_url_rule("/", view_func=lambda: self.app.send_static_file("index.html"))
        self.app.add_url_rule("/state", view_func=self.get_state)
        self.app.add_url_rule("/feed/<name>", view_func=self.feed)
        self.app.add_url_rule("/collect/<action>", view_func=self.collect, methods=["POST"])

    def start(self):
        # Runs in a background thread
        thread = threading.Thread(target=self.app.run, kwargs={"host": "0.0.0.0", "port": self.port, "threaded": True}, daemon=True)
        thread.start()
        log.info("Dashboard on http://localhost:%d, from other devices http://%s.local:%d", self.port, socket.gethostname(), self.port)

    def human_side(self):
        # The color on the human's side
        return self.vision.human_side if self.vision is not None else chess.WHITE

    def last_result(self):
        return self.vision.last if self.vision is not None else None

    def feeds(self):
        # {name: (source of the frames, transform into the image to show or None)}
        feeds = {}
        if self.top_camera is not None:
            feeds["top"] = (self.top_camera.latest, None)
        if self.wrist_camera is not None:
            feeds["wrist"] = (self.wrist_camera.latest, None)
        if self.vision is not None:
            feeds["detections"] = (self.last_result, lambda result: self.vision.recognizer.draw_detections(result.frame, result.detections))
            feeds["top-down"] = (self.last_result, self.top_down_image)
            feeds["masks"] = (self.top_camera.latest, self.masks_image)
        if self.collector is not None:
            feeds["collect"] = (self.top_camera.latest, self.collector.draw)
        return feeds

    def top_down_image(self, result):
        # The frame seen from above, with the grid, the square names and the piece recognized on each square
        human_side = self.human_side()
        view = self.vision.calibration.top_down(result.frame, TOP_DOWN_MARGIN)
        view = draw_squares(view, TOP_DOWN_MARGIN, human_side)
        return draw_pieces(view, result.probs, TOP_DOWN_MARGIN, human_side, result.wrong)

    def masks_image(self, frame):
        # The pixels taken for white and black pieces on the top-down view, as the color estimator masks them
        return draw_squares(self.vision.color.draw_masks(self.vision.calibration.top_down(frame)), human_side=self.human_side())

    def get_state(self):
        logs_after = request.args.get("logs_after", -1, type=int)
        state = {
            "orientation": chess.COLOR_NAMES[self.human_side()],  # color at the bottom of the boards
            "feeds": list(self.feeds()),
            "now": time.time(),
            "logs": self.logs.after(logs_after) if self.logs is not None else [],
        }
        if self.board is not None:
            clocks = self.game.clocks if self.game is not None else None
            state["game"] = game_state(self.board.snapshot(), clocks)
        if self.last_result() is not None:
            state["vision"] = vision_state(self.last_result())
        if self.collector is not None:
            state["collect"] = self.collector.state()
        return jsonify(state)

    def collect(self, action):
        # Buttons of the collect panel: layout (with ?pieces=n), capture, drop
        if self.collector is None:
            abort(404)
        if action == "layout":
            try:
                self.collector.new_layout(request.args.get("pieces", 12, type=int))
            except ValueError as error:
                return jsonify({"error": str(error)}), 400
        elif action == "capture":
            if not self.collector.capture():
                return jsonify({"error": "Still capturing the last layout"}), 409
        elif action == "drop":
            self.collector.drop()
        else:
            abort(404)
        return jsonify(self.collector.state())

    def feed(self, name):
        # MJPEG stream, encoded here only while someone is watching
        feeds = self.feeds()
        if name not in feeds:
            abort(404)
        source, transform = feeds[name]

        def frames():
            last = None
            while True:
                frame = source()
                if frame is not None and frame is not last:  # skip frames already sent
                    last = frame
                    image = transform(frame) if transform else frame
                    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                time.sleep(1 / config.DASHBOARD_FEED_FPS)

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
