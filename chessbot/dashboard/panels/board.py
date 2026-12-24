"""
The Board tab, where you calibrate the top camera.

The live image shows the lines between the squares according to the saved calibration, so you can see if it's still good.
To make a new one, clear the board and press Calibrate: we use the current frame and show a preview. Nothing changes until
you save it. After that, the collection uses it right away and the game from the next one.
"""

import time

import cv2
from flask import Response, abort, jsonify

from chessbot.dashboard.panels import Panel
from chessbot.vision.calibration import calibrate
from chessbot.vision.calibration.calibration import Calibration


class BoardPanel(Panel):

    name = "board"

    def __init__(self, camera):
        self.camera = camera
        self.pending = None  # the new calibration until it's saved, as {"frame", "calibration", "report", "time"}

    def routes(self, blueprint):
        blueprint.post("/calibrate")(self.calibrate)
        blueprint.post("/save")(self.save)
        blueprint.post("/discard")(self.discard)
        blueprint.get("/preview.jpg")(self.preview)

    def calibrate(self):
        frame = self.camera.latest() if self.camera is not None else None
        if frame is None:
            raise RuntimeError("No frame from the top camera")
        calibration, report = calibrate.check(frame)
        self.pending = {"frame": frame, "calibration": calibration, "report": report, "time": time.time()}
        return jsonify(self.state())

    def save(self):
        if self.pending is None:
            raise RuntimeError("Nothing to save: calibrate first")
        calibrate.save(self.pending["frame"], self.pending["calibration"])
        self.pending = None
        return jsonify(self.state())

    def discard(self):
        self.pending = None
        return jsonify(self.state())

    def preview(self):
        # The preview of the new calibration (see calibrate.preview)
        if self.pending is None:
            abort(404)
        ok, jpeg = cv2.imencode(".jpg", calibrate.preview(self.pending["frame"], self.pending["calibration"]))
        return Response(jpeg.tobytes(), mimetype="image/jpeg")

    def state(self):
        pending = self.pending
        return {
            "camera": self.camera is not None,
            "calibrated": Calibration.current() is not None,
            "pending": {"report": pending["report"], "time": pending["time"]} if pending is not None else None,
        }

    def feeds(self):
        if self.camera is None:
            return {}
        return {"grid": (self.camera.latest, self.grid_image)}

    def grid_image(self, frame):
        calibration = Calibration.current()
        return calibrate.draw_grid(frame, calibration) if calibration is not None else frame
