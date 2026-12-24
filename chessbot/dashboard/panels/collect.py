"""
The Collect tab, where you take the pictures to train the piece detector (see vision/recognition/collect.py).

It shows the live top camera with the layout to set up drawn over it: a box and a symbol for each piece.
"""

from flask import jsonify, request

from chessbot.dashboard.panels import Panel
from chessbot.dashboard.symbols import draw_piece


class CollectPanel(Panel):

    name = "collect"

    def __init__(self, collector, camera):
        self.collector = collector  # None if there is no top camera
        self.camera = camera

    def routes(self, blueprint):
        blueprint.post("/layout")(self.layout)
        blueprint.post("/capture")(self.capture)
        blueprint.post("/drop")(self.drop)

    def need(self):
        if self.collector is None:
            raise RuntimeError("No top camera: nothing to collect")
        return self.collector

    def layout(self):
        self.need().new_layout(int((request.get_json(silent=True) or {}).get("pieces", 12)))
        return jsonify(self.state())

    def capture(self):
        if not self.need().capture():
            raise RuntimeError("Still capturing the last layout")
        return jsonify(self.state())

    def drop(self):
        self.need().drop()
        return jsonify(self.state())

    def state(self):
        return self.collector.state() if self.collector is not None else {"error": "No top camera"}

    def feeds(self):
        return {"collect": (self.camera.latest, self.layout_image)} if self.collector is not None else {}

    def layout_image(self, frame):
        return self.collector.draw(frame, draw_piece)
