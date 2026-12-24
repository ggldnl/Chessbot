"""
The web dashboard, with one tab per panel and the logs below. Open http://<pi address>:8000 from the same network.

The panels (see panels/) don't do much themselves, they just connect a part of the robot to the page. Each one has:
- name: the name of its tab, which is also how its routes start (/arm/...)
- state(): what the tab shows. The page asks for it on /state, again and again
- feeds(): its camera streams, served as MJPEG on /feed/<name>
- routes(blueprint): what its buttons do

If a button can't do its job right now it raises an error, which we log and show on the page.
The images are shown as they come from the camera, so from the robot's side. We never rotate them.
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
        # logs is the handler that remembers the log lines (see main.py)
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
        # Runs until Ctrl+C
        log.info("Dashboard on http://localhost:%d, from other devices http://%s.local:%d", self.port, socket.gethostname(), self.port)
        self.app.run(host="0.0.0.0", port=self.port, threaded=True)

    def error(self, error):
        # When a route fails, send the page {"error": message}
        if isinstance(error, HTTPException):
            return error
        if isinstance(error, (RuntimeError, ValueError, OSError)):
            log.warning("%s", error)  # not a bug, just a button that can't do its job right now
        else:
            log.exception("Dashboard error on %s", request.path)
        return jsonify({"error": str(error)}), 400

    def feeds(self):
        # All the streams, as {name: (function that gives a frame, function that turns it into the image to show, or None)}
        return {name: feed for panel in self.panels for name, feed in panel.feeds().items()}

    def panel_state(self, panel):
        # If a panel fails, the others should still work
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
        # An MJPEG stream. The page closes the streams of the tabs you can't see, so we only encode what someone is watching
        feeds = self.feeds()
        if name not in feeds:
            abort(404)
        source, transform = feeds[name]

        def frames():
            last = None
            while True:
                frame = source()
                if frame is not None and frame is not last:  # don't send the same frame twice
                    last = frame
                    image = transform(frame) if transform else frame
                    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                time.sleep(1 / config.DASHBOARD_FEED_FPS)

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
