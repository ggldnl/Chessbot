"""
Web dashboard: one tab per panel, the logs under them. Open http://<pi address>:8000 from the same network.

Each panel (see panels/) is a thin layer over a block of the robot, and gives:
- name: its tab, and the prefix of its routes (/arm/...)
- state(): what its tab shows, polled by the page on /state
- feeds(): its camera streams, served as MJPEG on /feed/<name>
- routes(blueprint): its buttons

A button that cannot be done now raises an error: it is logged and shown on the page.
Images are shown as they come, from the robot's side, never rotated.
"""

import logging
import socket
import time

import cv2
from flask import Blueprint, Flask, Response, abort, jsonify, request
from werkzeug.exceptions import HTTPException

from chessbot import config

log = logging.getLogger(__name__)


class Dashboard:

    def __init__(self, logs, panels, port=config.DASHBOARD_PORT):
        # logs: the handler keeping the log lines (see main.py)
        self.logs = logs
        self.panels = panels
        self.port = port

        self.app = Flask(__name__, static_folder="static", static_url_path="")
        self.app.add_url_rule("/", view_func=lambda: self.app.send_static_file("index.html"))
        self.app.add_url_rule("/state", view_func=self.get_state)
        self.app.add_url_rule("/feed/<name>", view_func=self.feed)
        self.app.register_error_handler(Exception, self.error)
        for panel in panels:
            blueprint = Blueprint(panel.name, __name__, url_prefix=f"/{panel.name}")
            panel.routes(blueprint)
            self.app.register_blueprint(blueprint)

    def run(self):
        # Serves until Ctrl+C
        log.info("Dashboard on http://localhost:%d, from other devices http://%s.local:%d", self.port, socket.gethostname(), self.port)
        self.app.run(host="0.0.0.0", port=self.port, threaded=True)

    def error(self, error):
        # Errors of the routes, as {"error": message} for the page
        if isinstance(error, HTTPException):
            return error
        if isinstance(error, (RuntimeError, ValueError, OSError)):
            log.warning("%s", error)  # a button that cannot be done now
        else:
            log.exception("Dashboard error on %s", request.path)
        return jsonify({"error": str(error)}), 400

    def feeds(self):
        # {name: (source of the frames, transform into the image to show or None)}
        return {name: feed for panel in self.panels for name, feed in panel.feeds().items()}

    def panel_state(self, panel):
        # A panel that cannot tell its state does not stop the others
        try:
            return panel.state()
        except Exception as error:
            log.debug("State of the %s panel failed", panel.name, exc_info=True)
            return {"error": str(error)}

    def get_state(self):
        logs_after = request.args.get("logs_after", -1, type=int)
        return jsonify({
            "now": time.time(),
            "feeds": list(self.feeds()),
            "logs": self.logs.after(logs_after) if self.logs is not None else [],
            "panels": {panel.name: self.panel_state(panel) for panel in self.panels},
        })

    def feed(self, name):
        # MJPEG stream, encoded only while someone is watching: the page closes the streams of hidden tabs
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
