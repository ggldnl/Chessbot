"""
Collects the pictures the piece detector is trained on, from the dashboard.

YOLO learns from pictures with a box drawn around every piece. Drawing the boxes by hand would take forever, but we don't
have to: we know how big the pieces are, and the calibration tells where a piece on a given square ends up in the image
(see Calibration.piece_box). So we choose a random layout, the dashboard draws its boxes on the camera image, you put each
piece in its box, and we take a few pictures. Then a new layout comes up.

YOLO has to see each piece on many different squares, or it will learn where the pieces are instead of what they look like.
Try to collect a few hundred layouts, some with only one kind of piece and some with an empty board. While the pictures of a
layout are being taken, change what you can: the light, how the pieces are turned, a hand moving away.

The pictures go in SHOTS_DIR. For each of them, shots.json says what is on the board and which calibration we had at that
moment, so you can calibrate the camera again between sessions.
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
FRAME_INTERVAL = 2.0  # seconds between one frame and the next
BOX_COLOR = (0, 255, 255)
CROP_COLOR = (255, 0, 255)


def shots_file(shots_dir=config.SHOTS_DIR):
    return shots_dir / "shots.json"


def load_shots(shots_dir=config.SHOTS_DIR):
    # All the shots so far, as a list of {"image": file name, "fen": what is on the board, "layout": number of the capture,
    # "camera": calibration}
    path = shots_file(shots_dir)
    return json.loads(path.read_text()) if path.exists() else []


def save_shots(shots, shots_dir=config.SHOTS_DIR):
    shots_file(shots_dir).write_text(json.dumps(shots, indent=1))


def draw_letter(image, piece, centre, size):
    # Write the letter of a piece (uppercase for white) on the image itself, centred on a point in pixels
    ink = (255, 255, 255) if piece.color == chess.WHITE else (0, 0, 0)
    corner = (int(centre[0]) - size // 3, int(centre[1]) + size // 3)
    cv2.putText(image, piece.symbol(), corner, cv2.FONT_HERSHEY_SIMPLEX, size / 30, (0, 0, 255), 5)
    cv2.putText(image, piece.symbol(), corner, cv2.FONT_HERSHEY_SIMPLEX, size / 30, ink, 2)


def random_layout(pieces):
    # Take some random pieces of a full set and put them on random squares, named as in the calibration
    board = chess.Board(None)
    for symbol, square in zip(random.sample(FULL_SET, pieces), random.sample(chess.SQUARES, pieces)):
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


class Collector:

    def __init__(self, camera, shots_dir=config.SHOTS_DIR):
        self.camera = camera
        self.shots_dir = shots_dir
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        self.layout = random_layout(12)  # the layout to set up now
        self.captured = None  # number of the last capture, in case we want to drop it
        self.busy = False  # True while we take the pictures
        self.lock = threading.Lock()

    def new_layout(self, pieces):
        if not 0 <= pieces <= len(FULL_SET):
            raise ValueError(f"A layout has 0 to {len(FULL_SET)} pieces")
        self.layout = random_layout(pieces)

    def capture(self):
        # Start taking pictures of the layout in the background. Returns False if we are already doing it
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
                # Move on to a new layout, or the next capture would save the same position again. If someone
                # already asked for another one during the capture, keep theirs
                if self.layout.board_fen() == layout.board_fen():
                    self.layout = random_layout(len(layout.piece_map()))
            log.info("Layout %d captured, %d frames in all", number, len(shots))
        finally:
            self.busy = False

    def drop(self):
        # Forget the last capture, for when a piece was in the wrong place
        with self.lock:
            if self.captured is None:
                return
            shots = load_shots(self.shots_dir)
            for shot in shots:
                if shot["layout"] == self.captured:
                    self.layout = chess.Board(None)  # show it again, so it can be set up right this time
                    self.layout.set_board_fen(shot["fen"])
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
            "layouts": len({shot["fen"] for shot in shots}),  # the same position captured twice counts once
            "frames": len(shots),
            "counts": counts,  # how many times each piece appears in the frames
        }

    def draw(self, frame, draw_piece=draw_letter):
        # Draw the boxes of the pieces to set up on a copy of a camera frame, along with the part of the image YOLO
        # will see. To draw the pieces we call draw_piece(image, piece, centre in pixels, size in pixels)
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
            draw_piece(out, piece, centre, int(np.clip(0.8 * (bx1 - bx0), 16, 64)))  # more or less as wide as the box
        return out
