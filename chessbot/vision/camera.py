"""
Reads a camera with OpenCV.

- grab() waits for a new frame, one we haven't grabbed before
- grab_all() waits in the same way, but returns all the frames since the last grab. The vision averages them
- latest() returns the last frame without waiting, which is what the dashboard needs

Everyone gets the same frames, so make a copy before drawing on one.
"""

import atexit
import logging
import threading
from collections import deque

import cv2

from chessbot import config

log = logging.getLogger(__name__)

# From degrees clockwise to the OpenCV flag
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
RECENT_FRAMES = 10  # how many frames we keep for grab_all(), more than the camera takes between two steps of the vision


class Camera:
    """
    A background thread reads the camera all the time, so we never get an old frame
    """

    def __init__(self, index, rotation=0, timeout=5):
        self.index = index
        self.rotation = ROTATIONS[rotation]  # clockwise, 0, 90, 180 or 270
        self.timeout = timeout  # how many seconds grab() waits before giving up
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)  # the camera ignores these if it doesn't support them
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        for _ in range(30):  # give the auto exposure some time to settle
            self.cap.read()

        self.frame = None
        self.count = 0  # how many frames we read so far
        self.grabbed = 0  # value of count at the last grab
        self.recent = deque(maxlen=RECENT_FRAMES)  # the last frames, as (count, frame)
        self.error = None  # set if the camera stops working
        self.new_frame = threading.Condition()
        self.closing = False
        self.thread = threading.Thread(target=self.read_frames, daemon=True)
        self.thread.start()

        # We must stop the thread before Python exits, or cap.read() crashes with "FATAL: exception not rethrown"
        atexit.register(self.close)
        log.info("Camera %s open", index)

    def read_frames(self):
        # Runs in the background thread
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
        # Stop the thread and release the camera. Calling it twice is fine
        self.closing = True
        self.thread.join(timeout=self.timeout)
        self.cap.release()

    def latest(self):
        # The last frame, or None if there isn't one yet
        return self.frame

    def wait(self):
        # Wait for a frame we haven't grabbed yet. The caller must already hold new_frame
        if not self.new_frame.wait_for(lambda: self.count > self.grabbed or self.error, self.timeout):
            raise RuntimeError(f"No frame from camera {self.index} for {self.timeout} s")
        if self.error:
            raise self.error

    def grab(self):
        # Wait for a frame we haven't grabbed yet and return it
        with self.new_frame:
            self.wait()
            self.grabbed = self.count
            return self.frame

    def grab_all(self):
        # Wait for a new frame, then return all those since the last grab, oldest first. Never more than RECENT_FRAMES
        with self.new_frame:
            self.wait()
            frames = [frame for count, frame in self.recent if count > self.grabbed]
            self.grabbed = self.count
            return frames

