"""
Web dashboard with the game, the vision data, the camera feeds and the logs.

It reads from the other blocks by itself in the Flask thread, the status line comes from chessbot.status.
Every block is optional. The masks feed needs only the top camera, so it shows the piece colors before any game.
Boards are shown from the human's side. Images are shown as they come, from the robot's side, never rotated.

The page polls /state and shows the feeds as MJPEG streams.
Open http://<pi address>:8000 from the same network.
"""

import collections
import logging
import socket
import threading
import time

import chess
import cv2
from flask import Flask, Response, abort, jsonify, request

from chessbot import config, status
from chessbot.vision.board import draw_squares, warp, warp_wide
from chessbot.vision.calibration.camera_model import load_calibration
from chessbot.vision.detection.detector import Detector

log = logging.getLogger(__name__)


def game_state(board, clocks):
    # clocks: {"white": seconds, "black": seconds, "running": bool, "at": time} or None
    return {
        "fen": board.fen(),
        "turn": chess.COLOR_NAMES[board.turn],
        "last_move": board.peek().uci() if board.move_stack else None,
        "moves": board.root().variation_san(board.move_stack),  # "1. e4 e5 2. Nf3"
        "clocks": clocks,
    }


def sides_state(sides):
    return {
        "human": chess.COLOR_NAMES[sides.human] if sides.human is not None else None,
        "cover": sides.cover,
    }


def blob_state(blob):
    return {
        "square": chess.square_name(blob.square),
        "color": chess.COLOR_NAMES[blob.color],
        "appeared": blob.appeared,
        "hidden": blob.hidden,
    }


def vision_state(result):
    return {
        "settled": result.settled,
        "move": result.move.uci() if result.move else None,
        "wrong": [chess.square_name(sq) for sq in result.wrong],
        "blobs": [blob_state(blob) for blob in result.changes.blobs],  # pieces that appeared and vanished
        "moved": [chess.square_name(sq) for sq in result.fit.squares] if result.fit else [],  # squares the fit's moves change
        "probs": {chess.square_name(sq): p for sq, p in result.probs.items()} if result.probs else None,
    }


class LogLines(logging.Handler):
    # Keeps the latest log lines, each with an increasing id

    def __init__(self, size=config.DASHBOARD_LOG_LINES):
        super().__init__()
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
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


class Dashboard:

    def __init__(self, board=None, top_camera=None, vision=None, wrist_camera=None, game=None, port=config.DASHBOARD_PORT):
        # board: a GameBoard, game: the Lichess client (for the clocks)
        self.calibration = load_calibration()
        self.calibration_frame = cv2.imread(str(config.CALIBRATION_FRAME))
        if self.calibration_frame is None:
            raise FileNotFoundError("No board calibration, run: python -m chessbot.vision.calibration.calibrate")
        self.board = board
        self.top_camera = top_camera
        self.vision = vision
        self.wrist_camera = wrist_camera
        self.game = game
        self.port = port
        self.detector = None  # for the masks feed, made on the first frame
        self.logs = LogLines()
        logging.getLogger().addHandler(self.logs)

        self.app = Flask(__name__, static_folder="static", static_url_path="")
        self.app.add_url_rule("/", view_func=lambda: self.app.send_static_file("index.html"))
        self.app.add_url_rule("/state", view_func=self.get_state)
        self.app.add_url_rule("/feed/<name>", view_func=self.feed)
        self.app.add_url_rule("/calibration.png", view_func=self.calibration_image)

    def start(self):
        # Runs in a background thread
        thread = threading.Thread(target=self.app.run, kwargs={"host": "0.0.0.0", "port": self.port, "threaded": True}, daemon=True)
        thread.start()
        log.info("Dashboard on http://localhost:%d, from other devices http://%s.local:%d", self.port, socket.gethostname(), self.port)

    def human_side(self):
        # The color on the human's side
        return self.vision.human_side if self.vision is not None else chess.WHITE

    def feeds(self):
        # {name: (source of the frames, transform into the image to show or None)}
        feeds = {}
        if self.top_camera is not None:
            feeds["board"] = (self.top_camera.latest, None)
            feeds["top-down"] = (self.top_camera.latest, lambda frame: draw_squares(*warp_wide(frame, self.calibration.H), human_side=self.human_side()))
            feeds["masks"] = (self.top_camera.latest, self.masks_image)
        if self.wrist_camera is not None:
            feeds["wrist"] = (self.wrist_camera.latest, None)
        return feeds

    def masks_image(self, frame):
        # The pixels taken for white and black pieces in a camera frame, as the vision masks them
        if self.detector is None:
            self.detector = Detector(self.calibration, frame.shape)
        image = self.detector.shrink(frame)
        return self.detector.draw_masks(image, self.detector.masks(image))

    def calibration_image(self):
        # Top-down view of the calibration frame, squares named for ?human=white or black
        human_side = chess.BLACK if request.args.get("human") == "black" else chess.WHITE
        image = draw_squares(warp(self.calibration_frame, self.calibration.H), human_side=human_side)
        ok, png = cv2.imencode(".png", image)
        return Response(png.tobytes(), mimetype="image/png")

    def get_state(self):
        logs_after = request.args.get("logs_after", -1, type=int)
        state = {
            "status": status.text,
            "orientation": chess.COLOR_NAMES[self.human_side()],  # color at the bottom of the boards
            "feeds": list(self.feeds()),
            "now": time.time(),
            "logs": self.logs.after(logs_after),
        }
        if self.board is not None:
            clocks = self.game.clocks if self.game is not None else None
            state["game"] = game_state(self.board.snapshot(), clocks)
        if self.vision is not None and self.vision.sides is not None:
            state["sides"] = sides_state(self.vision.sides)
        if self.vision is not None and self.vision.last is not None:
            state["vision"] = vision_state(self.vision.last)
        return jsonify(state)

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
