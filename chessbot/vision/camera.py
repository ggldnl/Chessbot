"""
A live OpenCV camera.

It gives frames in two ways:
- grab(): a frame newer than the last one grab() returned, for the one consumer that must not see a frame twice (vision)
- latest(): the last frame, right away, for anyone who just wants to look (the dashboard)

Frames are shared between consumers: never modify one, make a copy.
"""

import atexit
import logging
import threading

import cv2

from chessbot import config

log = logging.getLogger(__name__)

# Clockwise rotations, in degrees, to the OpenCV flag that does them
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Camera:
    """
    A live camera. A background thread keeps reading it, so the driver buffer never holds old frames
    and the latest one is always available
    """

    def __init__(self, index, rotation=0, timeout=5):
        self.index = index
        self.rotation = ROTATIONS[rotation]  # every frame is turned clockwise by rotation degrees: 0, 90, 180 or 270
        self.timeout = timeout  # seconds without a new frame before grab() gives up
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)  # ignored if the camera does not support it
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        for _ in range(30):  # let auto exposure and white balance settle
            self.cap.read()

        self.frame = None
        self.count = 0  # frames read so far
        self.grabbed = 0  # count of the last frame grab() returned
        self.error = None  # set by the reading thread if the camera stops working
        self.new_frame = threading.Condition()
        self.closing = False
        self.thread = threading.Thread(target=self.read_frames, daemon=True)
        self.thread.start()

        # A thread still inside cap.read() when Python exits aborts the program ("FATAL: exception not
        # rethrown"): stop it first. atexit runs before Python shuts the threads down
        atexit.register(self.close)
        log.info("Camera %s open", index)

    def read_frames(self):
        # Background thread
        while not self.closing:
            ok, frame = self.cap.read()
            with self.new_frame:
                if not ok:
                    self.error = RuntimeError(f"Cannot read from camera {self.index}")
                    self.new_frame.notify_all()
                    return
                self.frame = cv2.rotate(frame, self.rotation) if self.rotation is not None else frame
                self.count += 1
                self.new_frame.notify_all()

    def close(self):
        # Stops the reading thread and releases the camera, safe to call more than once
        self.closing = True
        self.thread.join(timeout=self.timeout)
        self.cap.release()

    def latest(self):
        # The last frame read, None before the first one
        return self.frame

    def grab(self):
        # A frame newer than the one the previous call returned, waits for it if needed
        with self.new_frame:
            if not self.new_frame.wait_for(lambda: self.count > self.grabbed or self.error, self.timeout):
                raise RuntimeError(f"No frame from camera {self.index} for {self.timeout} s")
            if self.error:
                raise self.error
            self.grabbed = self.count
            return self.frame

