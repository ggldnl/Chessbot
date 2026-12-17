"""
Collects frames to train the piece detector, driven from the dashboard.

YOLO learns from images with a box drawn around every piece. The boxes come from the geometry instead of being
drawn by hand: with the calibration, a piece of known size standing on a known square can be projected into the
image (see Calibration.piece_box). So the collector picks a random layout of pieces, the dashboard draws their
boxes on the camera image, you set the pieces up where the boxes are and capture a few frames of it.

YOLO needs to see each piece on many squares, or it learns where the pieces stand instead of what they look like:
aim for some hundred layouts, with a few of one piece only and of the empty board. Between the frames of a
layout, change what you can: the light, the way pieces are turned, a hand moving away.

Shots are saved in SHOTS_DIR, each with what is on the board and the calibration it was taken with in shots.json,
so the camera can be calibrated again between sessions. The collector always uses the calibration saved last.
"""

import json
import logging
import random
import threading
import time

import chess
import cv2
import numpy as np

from chessbot import config
from chessbot.vision.board import label_of, square_center
from chessbot.vision.calibration.calibration import Calibration

log = logging.getLogger(__name__)

FULL_SET = "KQRRBBNNPPPPPPPPkqrrbbnnpppppppp"
FRAMES_PER_LAYOUT = 3
FRAME_INTERVAL = 2.0  # seconds between the frames of a layout
BOX_COLOR = (0, 255, 255)
CROP_COLOR = (255, 0, 255)

def shots_file(shots_dir=config.SHOTS_DIR):
    return shots_dir / "shots.json"


def load_shots(shots_dir=config.SHOTS_DIR):
    # [{"image": file name, "fen": pieces on the board, "layout": number, "camera": calibration}]
    path = shots_file(shots_dir)
    return json.loads(path.read_text()) if path.exists() else []


def save_shots(shots, shots_dir=config.SHOTS_DIR):
    shots_file(shots_dir).write_text(json.dumps(shots, indent=1))


def draw_letter(image, piece, centre, size):
    # The letter of a piece (uppercase for white) centred on centre, in pixels, on image in place
    ink = (255, 255, 255) if piece.color == chess.WHITE else (0, 0, 0)
    corner = (int(centre[0]) - size // 3, int(centre[1]) + size // 3)
    cv2.putText(image, piece.symbol(), corner, cv2.FONT_HERSHEY_SIMPLEX, size / 30, (0, 0, 255), 5)
    cv2.putText(image, piece.symbol(), corner, cv2.FONT_HERSHEY_SIMPLEX, size / 30, ink, 2)


def random_layout(pieces):
    # Board with pieces random pieces of a full set on random squares, squares named as in the calibration
    board = chess.Board(None)
    for symbol, square in zip(random.sample(FULL_SET, pieces), random.sample(chess.SQUARES, pieces)):
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


class Collector:

    def __init__(self, camera, shots_dir=config.SHOTS_DIR):
        self.camera = camera
        self.shots_dir = shots_dir
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        self.layout = random_layout(12)  # the one to set up
        self.captured = None  # number of the last layout captured, to drop it
        self.busy = False  # capturing
        self.lock = threading.Lock()

    def new_layout(self, pieces):
        if not 0 <= pieces <= len(FULL_SET):
            raise ValueError(f"A layout has 0 to {len(FULL_SET)} pieces")
        self.layout = random_layout(pieces)

    def capture(self):
        # Takes FRAMES_PER_LAYOUT frames of the layout in a background thread, False if already capturing
        if Calibration.current() is None:
            raise RuntimeError("No board calibration: calibrate the board first")
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        threading.Thread(target=self.take_frames, args=(self.layout.copy(),), daemon=True).start()
        return True

    def take_frames(self, layout):
        try:
            calibration = Calibration.current()
            frames = []
            for i in range(FRAMES_PER_LAYOUT):
                if i:
                    time.sleep(FRAME_INTERVAL)
                frame = self.camera.latest()
                calibration.check_size(frame)
                frames.append(frame)
            with self.lock:
                shots = load_shots(self.shots_dir)
                number = 1 + max((shot["layout"] for shot in shots), default=-1)
                for i, frame in enumerate(frames):
                    name = f"layout{number:04d}_{i}.jpg"
                    cv2.imwrite(str(self.shots_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    shots.append({"image": name, "fen": layout.board_fen(), "layout": number, "camera": calibration.to_json()})
                save_shots(shots, self.shots_dir)
                self.captured = number
            log.info("Layout %d captured, %d frames in all", number, len(shots))
        finally:
            self.busy = False

    def drop(self):
        # Forgets the last layout captured, for one set up wrong
        with self.lock:
            if self.captured is None:
                return
            shots = load_shots(self.shots_dir)
            for shot in shots:
                if shot["layout"] == self.captured:
                    (self.shots_dir / shot["image"]).unlink(missing_ok=True)
            save_shots([shot for shot in shots if shot["layout"] != self.captured], self.shots_dir)
            log.info("Layout %d dropped", self.captured)
            self.captured = None

    def state(self):
        shots = load_shots(self.shots_dir)
        counts = {}
        for shot in shots:
            for piece in chess.Board(shot["fen"] + " w - - 0 1").piece_map().values():
                counts[label_of(piece)] = counts.get(label_of(piece), 0) + 1
        return {
            "fen": self.layout.board_fen(),
            "busy": self.busy,
            "captured": self.captured,
            "layouts": len({shot["layout"] for shot in shots}),
            "frames": len(shots),
            "counts": counts,  # pieces seen in all the frames, by label
        }

    def draw(self, frame, draw_piece=draw_letter):
        # The boxes of the layout's pieces on a copy of a camera frame, and the crop YOLO will see. Each piece
        # is drawn on its square by draw_piece(image, piece, centre in pixels, size in pixels)
        calibration = Calibration.current()
        if calibration is None:
            return frame
        out = frame.copy()
        x0, y0, x1, y1 = calibration.crop_region()
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), CROP_COLOR, 1)
        for square, piece in self.layout.piece_map().items():
            bx0, by0, bx1, by1 = (int(v) for v in calibration.piece_box(square, piece.piece_type))
            cv2.rectangle(out, (bx0, by0), (bx1, by1), BOX_COLOR, 1)
            centre = calibration.project([(*square_center(square), 0)])[0]
            draw_piece(out, piece, centre, int(np.clip(0.8 * (bx1 - bx0), 16, 64)))  # about as wide as the box
        return out
