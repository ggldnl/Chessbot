"""
Web dashboard showing the game, what the vision sees, the camera feeds and the logs.

It holds a reference to every block and reads from them on its own, in the Flask server thread:
the rest of the program never has to feed it, and the camera feeds stay live whatever the game loop
is doing. The only thing pushed to it is the status line (dashboard.status = "...").
The log lines of the whole program reach it through a logging handler.
Every block is optional, so the vision tools can show only what they have.
Every board is shown from the human's side, with the squares named after the color the vision read there.

The page polls /state a few times per second, asking only for the log lines it does not have yet,
and shows the feeds as MJPEG streams.
Open http://<pi address>:8000 from any browser on the same network.
"""

import collections
import logging
import socket
import threading
import time

import chess
import cv2
from flask import Flask, Response, abort, jsonify, request

from chessbot import config
from chessbot.vision.board import draw_squares, warp, warp_wide
from chessbot.vision.calibration.camera_model import load_calibration

log = logging.getLogger(__name__)


def game_state(board, clocks):
    # board: a snapshot, clocks: {"white": seconds, "black": seconds, "running": bool, "at": time} or None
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
        "score": round(sides.score, 1),
        "threshold": config.SIDES_THRESHOLD,
        "brightening": sides.brightening,
    }


def vision_state(result):
    return {
        "settled": result.settled,
        "move": result.move.uci() if result.move else None,
        "wrong": [chess.square_name(sq) for sq in result.wrong],
        "threshold": config.CHANGE_THRESHOLD,
        "changes": {chess.square_name(sq): round(v, 1) for sq, v in result.changes.items()},
        "probs": {chess.square_name(sq): p for sq, p in result.probs.items()} if result.probs else None,
    }


class LogLines(logging.Handler):
    # Keeps the latest log lines of the whole program, each with an increasing id

    def __init__(self, size=config.DASHBOARD_LOG_LINES):
        super().__init__()
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
        self.lines = collections.deque(maxlen=size)
        self.next_id = 0

    def emit(self, record):
        # Called with the handler's lock held
        self.lines.append({"id": self.next_id, "level": record.levelname, "text": self.format(record)})
        self.next_id += 1

    def after(self, line_id):
        # The lines newer than line_id. All of them if line_id is from before a restart of the program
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
        self.status = ""  # the line at the top of the page
        self.logs = LogLines()
        logging.getLogger().addHandler(self.logs)

        self.app = Flask(__name__, static_folder="static", static_url_path="")
        self.app.add_url_rule("/", view_func=lambda: self.app.send_static_file("index.html"))
        self.app.add_url_rule("/state", view_func=self.get_state)
        self.app.add_url_rule("/feed/<name>", view_func=self.feed)
        self.app.add_url_rule("/calibration.png", view_func=self.calibration_image)

    def start(self):
        # The server runs in a background thread
        thread = threading.Thread(target=self.app.run, kwargs={"host": "0.0.0.0", "port": self.port, "threaded": True}, daemon=True)
        thread.start()
        log.info("Dashboard on http://localhost:%d, from other devices http://%s.local:%d", self.port, socket.gethostname(), self.port)

    def human_side(self):
        # The color on the human's side, as the vision read it: every board is shown from there
        return self.vision.human_side if self.vision is not None else chess.WHITE

    def feeds(self):
        # {feed name: (camera, function that turns its frame into the image to show, or None)}
        feeds = {}
        if self.top_camera is not None:
            feeds["board"] = (self.top_camera, None)
            feeds["top-down"] = (self.top_camera, lambda frame: draw_squares(*warp_wide(frame, self.calibration.H), bottom=self.human_side()))
        if self.wrist_camera is not None:
            feeds["wrist"] = (self.wrist_camera, None)
        return feeds

    def calibration_image(self):
        # The empty board saved by the calibration, seen from above, with the squares named as seen from ?bottom=white or black
        bottom = chess.BLACK if request.args.get("bottom") == "black" else chess.WHITE
        image = draw_squares(warp(self.calibration_frame, self.calibration.H), bottom=bottom)
        ok, png = cv2.imencode(".png", image)
        return Response(png.tobytes(), mimetype="image/png")

    def get_state(self):
        logs_after = request.args.get("logs_after", -1, type=int)
        state = {
            "status": self.status,
            "orientation": chess.COLOR_NAMES[self.human_side()],  # the color at the bottom of every board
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
        # MJPEG stream: the browser shows it as a live image. Frames are compressed here, in the server
        # thread, and only while a browser is watching, so the game loop never pays for it
        feeds = self.feeds()
        if name not in feeds:
            abort(404)
        camera, transform = feeds[name]

        def frames():
            last = None
            while True:
                frame = camera.latest()
                if frame is not None and frame is not last:  # skip frames already sent
                    last = frame
                    image = transform(frame) if transform else frame
                    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                time.sleep(1 / config.DASHBOARD_FEED_FPS)

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
