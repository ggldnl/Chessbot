"""
Recognizes the pieces on the live camera, to show them on the dashboard when no game is running. During a game there is no
need for this, because the vision is already doing it.

YOLO takes most of the CPU of the Pi, so we only run it while someone is looking, which means while they keep calling
latest(). If the model or the calibration change we load them again, so you can see right away how a new one does.
"""

import logging
import threading
import time
from pathlib import Path

from chessbot import config
from chessbot.vision.calibration.calibration import Calibration
from chessbot.vision.recognition.recognizer import Detector, Recognizer
from chessbot.vision.vision import Result

log = logging.getLogger(__name__)

IDLE_SECONDS = 3  # if nobody asks for a result for this long, we stop


def signature(checkpoint):
    # Something that changes whenever the files of the model do, or None if there is no model
    path = Path(checkpoint)
    try:
        files = sorted(path.iterdir()) if path.is_dir() else [path]
        stats = [(file.name, file.stat()) for file in files if file.is_file()]
    except FileNotFoundError:  # someone is replacing the model right now
        return None
    return tuple((name, stat.st_mtime, stat.st_size) for name, stat in stats) or None


class LiveRecognition:

    def __init__(self, camera, checkpoint=config.YOLO_MODEL):
        self.camera = camera  # None if there is no top camera
        self.checkpoint = checkpoint
        self.recognizer = None
        self.last = None  # the last Result, None if we are not running
        self.error = None  # what went wrong with the last frame, if anything
        self.detector = None
        self.loaded = None  # signature of the model we have loaded
        self.asked = 0  # last time someone called latest()
        self.thread = None
        self.lock = threading.Lock()

    def trained(self):
        return signature(self.checkpoint) is not None

    def missing(self):
        # What we are missing to run, or None if we have everything
        if self.camera is None:
            return "no top camera"
        if not self.trained():
            return "not trained"
        if Calibration.current() is None:
            return "board not calibrated"
        return None

    def latest(self):
        # The last result, or None if there isn't one yet. If we are not running, this starts us
        self.asked = time.time()
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()
        return self.last

    def run(self):
        while True:
            start = time.time()
            with self.lock:
                if start - self.asked > IDLE_SECONDS:
                    self.last = self.thread = None
                    return
            try:
                self.step()
                self.error = None
            except Exception as error:
                message = str(error) or type(error).__name__  # some errors have no message
                if message != self.error:  # say it once, not at every frame
                    log.warning("Recognition failed: %s", message)
                self.error = message
                self.last = None
                time.sleep(1)
            time.sleep(max(0, start + 1 / config.VISION_FPS - time.time()))

    def step(self):
        # Recognize the pieces in the last camera frame, unless we already did
        calibration, frame = Calibration.current(), self.camera.latest()
        found = signature(self.checkpoint)
        if calibration is None or found is None or frame is None:
            self.last = None
            return
        if found != self.loaded:
            self.detector = Detector(self.checkpoint)
            self.recognizer = None
            self.loaded = found
        if self.recognizer is None or self.recognizer.calibration is not calibration:
            self.recognizer = Recognizer(calibration, self.detector)
        elif self.last is not None and self.last.frame is frame:
            return
        calibration.check_size(frame)
        probs, detections = self.recognizer.inference(frame)
        self.last = Result(frame=frame, crop=self.recognizer.region, detections=detections, probs=probs)
