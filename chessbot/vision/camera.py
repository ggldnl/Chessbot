"""
Live OpenCV camera.

- grab(): waits for a frame newer than the last grab
- grab_all(): waits like grab(), then gives every frame since the last grab, for the vision to average them
- latest(): the last frame right away, for the dashboard

Frames are shared, copy them before modifying.
"""

import atexit
import logging
import threading
from collections import deque

import cv2

from chessbot import config

log = logging.getLogger(__name__)

# Clockwise degrees to OpenCV flag
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
RECENT_FRAMES = 10  # frames kept for grab_all(), more than the camera gives between two steps of the vision


class Camera:
    """
    A background thread keeps reading, so frames are never stale
    """

    def __init__(self, index, rotation=0, timeout=5):
        self.index = index
        self.rotation = ROTATIONS[rotation]  # clockwise, 0, 90, 180 or 270
        self.timeout = timeout  # seconds grab() waits for a frame
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)  # ignored if not supported
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        for _ in range(30):  # let auto exposure settle
            self.cap.read()

        self.frame = None
        self.count = 0  # frames read
        self.grabbed = 0  # count of the last grabbed frame
        self.recent = deque(maxlen=RECENT_FRAMES)  # (count, frame) of the last frames
        self.error = None  # set if the camera stops working
        self.new_frame = threading.Condition()
        self.closing = False
        self.thread = threading.Thread(target=self.read_frames, daemon=True)
        self.thread.start()

        # Stop the thread before exit, or cap.read() crashes with "FATAL: exception not rethrown"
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
                self.recent.append((self.count, self.frame))
                self.new_frame.notify_all()

    def close(self):
        # Stop the thread and release the camera, can be called twice
        self.closing = True
        self.thread.join(timeout=self.timeout)
        self.cap.release()

    def latest(self):
        # Last frame, None before the first one
        return self.frame

    def wait(self):
        # Wait for a frame newer than the last grab, holding new_frame
        if not self.new_frame.wait_for(lambda: self.count > self.grabbed or self.error, self.timeout):
            raise RuntimeError(f"No frame from camera {self.index} for {self.timeout} s")
        if self.error:
            raise self.error

    def grab(self):
        # Wait for a frame newer than the last grab
        with self.new_frame:
            self.wait()
            self.grabbed = self.count
            return self.frame

    def grab_all(self):
        # Wait for a frame newer than the last grab, then every frame since it, oldest first (at most RECENT_FRAMES)
        with self.new_frame:
            self.wait()
            frames = [frame for count, frame in self.recent if count > self.grabbed]
            self.grabbed = self.count
            return frames

