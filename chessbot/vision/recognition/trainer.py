"""
Lets the dashboard train the piece detector (the training itself is in train.py).

We run the training as a separate program with a low priority, so the dashboard stays responsive. You can stop it whenever
you want: the current model is only replaced at the very end. What train.py says goes to the logs, while the output of the
libraries is only shown if something fails.
"""

import collections
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time

from chessbot.vision.recognition.collect import load_shots

log = logging.getLogger(__name__)

TAG = "[train] "  # train.py puts this in front of its lines
EPOCH = re.compile(r"Epoch (\d+)/(\d+)")  # must match what train.py prints
SCORE = re.compile(r"Pieces found on their square: (.+)")


class Trainer:

    def __init__(self):
        self.process = None
        self.thread = None  # reads the output of the process
        self.stopping = False
        self.epoch = self.epochs = 0  # how many epochs are done, and how many there are
        self.first_epoch = None  # which epoch we saw end first, and when
        self.left = None  # seconds left, at most, since the training can also stop early
        self.score = None  # how many pieces the new model found, like "57/60 (95.0%)"
        self.failed = False  # True if the last training failed
        self.lock = threading.Lock()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        with self.lock:
            if self.running():
                raise RuntimeError("A training is already running")
            if not load_shots():
                raise RuntimeError("No training frames: collect them on the Collect tab first")
            self.stopping = self.failed = False
            self.epoch = self.epochs = 0
            self.first_epoch = self.left = self.score = None
            self.process = subprocess.Popen(
                ["nice", "-n", "15", sys.executable, "-u", "-m", "chessbot.vision.recognition.train"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                env={**os.environ, "YOLO_VERBOSE": "False"},  # we don't want the progress bars
                start_new_session=True,  # so when we stop it, its data loaders stop too
            )
            self.thread = threading.Thread(target=self.follow, args=(self.process,), daemon=True)
            self.thread.start()
        log.info("Training of the piece detector started")

    def stop(self):
        # This is also called when the dashboard closes
        with self.lock:
            if not self.running() or self.process.poll() is not None:
                return
            self.stopping = True
            os.killpg(self.process.pid, signal.SIGTERM)

    def follow(self, process):
        # Runs in a background thread and copies the output of the training to the logs, until it ends
        others = collections.deque(maxlen=20)  # the last lines from the libraries, to know why if it fails
        for line in process.stdout:
            line = line.strip()
            if not line.startswith(TAG):
                if line:
                    others.append(line)
                continue
            line = line.removeprefix(TAG)
            log.info("Training: %s", line)
            if match := EPOCH.match(line):
                self.add_epoch(int(match[1]), int(match[2]))
            elif match := SCORE.match(line):
                self.score = match[1]
        code = process.wait()
        if self.stopping:
            log.info("Training stopped, the model did not change")
        elif code:
            self.failed = True
            log.error("The training failed:\n%s", "\n".join(others))
        else:
            log.info("Training done")

    def add_epoch(self, epoch, epochs):
        # Guess how much time is left from how long the epochs take. We don't count the first one, because it also includes
        # the time it takes to start
        now = time.time()
        self.epoch, self.epochs = epoch, epochs
        if self.first_epoch is None:
            self.first_epoch = (epoch, now)
        elif epoch > self.first_epoch[0]:
            self.left = (now - self.first_epoch[1]) / (epoch - self.first_epoch[0]) * (epochs - epoch)

    def state(self):
        return {
            "running": self.running(),
            "epoch": self.epoch,
            "epochs": self.epochs,
            "left": self.left,
            "score": self.score,
            "failed": self.failed,
        }
