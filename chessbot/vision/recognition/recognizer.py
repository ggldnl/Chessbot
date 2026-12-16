"""
Piece recognition with YOLO: which piece stands on each square.

Detector wraps the YOLO model: it finds the pieces in an image, each as a box with its label and confidence.

Recognizer runs it on the part of the camera frame where pieces on the board can be, and places each box on a
square: the one where a piece of that label would have the box that overlaps it most (intersection over union),
worked out from the calibration. A box that overlaps no square's box by at least MIN_IOU is dropped (a piece
beside the board, a hand). When two boxes of the same label land on a square, the more confident one counts.

The result is an 8 x 8 x 13 matrix, [rank, file, label] with the labels of board.LABELS: for each square, the
confidence of each label, summing to 1. A square gets the confidence of the boxes placed on it, and empty gets
one minus the highest of them. Squares are named as in the calibration, white on the human's side, so
reshaped to (64, 13) the matrix is indexed by python-chess squares.
"""

from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np
from ultralytics import YOLO

from chessbot import config
from chessbot.vision.board import LABELS, game_square, piece_of, square_origin

BOX_COLOR = (0, 255, 0)
CROP_COLOR = (255, 0, 255)


@dataclass
class Detection:
    box: tuple  # x0, y0, x1, y1 in pixels
    label: str  # one of LABELS, not empty
    confidence: float


class Detector:

    def __init__(self, checkpoint=config.YOLO_MODEL):
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"No piece detector in {checkpoint}: collect frames from the dashboard, then train one with python -m chessbot.vision.recognition.train")
        self.model = YOLO(str(checkpoint))
        unknown = set(self.model.names.values()) - set(LABELS[1:])
        if unknown:
            raise ValueError(f"The piece detector in {checkpoint} has classes that are not pieces: {sorted(unknown)}")

    def inference(self, image):
        # The pieces found in image, as Detections
        result = self.model.predict(image, imgsz=config.YOLO_IMAGE_SIZE, conf=config.YOLO_CONFIDENCE, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        return [Detection(tuple(box), self.model.names[c], float(conf)) for box, c, conf in zip(boxes, classes, confidences)]


def iou(box, boxes):
    # Intersection over union of a box with each of boxes (n, 4)
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    inter = np.maximum(w, 0) * np.maximum(h, 0)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0)


class Recognizer:

    def __init__(self, calibration, detector):
        self.calibration = calibration
        self.detector = detector
        self.region = calibration.crop_region()
        # {label: (64, 4) boxes of a piece with that label on each square}
        self.expected = {
            label: np.array([calibration.piece_box(sq, piece_of(label).piece_type) for sq in chess.SQUARES])
            for label in LABELS[1:]
        }

    def detect(self, frame):
        # Detections on the board in a camera frame, boxes in frame pixels
        x0, y0, x1, y1 = self.region
        detections = self.detector.inference(frame[y0:y1, x0:x1])
        for d in detections:
            d.box = (d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0)
        return detections

    def place(self, detections):
        # The 8 x 8 x 13 matrix of the detections placed on the squares
        confidence = np.zeros((64, len(LABELS)))
        for d in detections:
            overlap = iou(d.box, self.expected[d.label])
            square = int(np.argmax(overlap))
            if overlap[square] >= config.MIN_IOU:
                i = LABELS.index(d.label)
                confidence[square, i] = max(confidence[square, i], d.confidence)
        confidence[:, 0] = 1 - confidence[:, 1:].max(axis=1)
        probs = confidence / confidence.sum(axis=1, keepdims=True)
        return probs.reshape(8, 8, len(LABELS))

    def inference(self, frame):
        # The 8 x 8 x 13 matrix of a camera frame, and the detections it comes from
        detections = self.detect(frame)
        return self.place(detections), detections

    def draw_detections(self, frame, detections):
        # The boxes with their label and confidence on a copy of a camera frame, and the crop YOLO sees
        out = frame.copy()
        x0, y0, x1, y1 = self.region
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), CROP_COLOR, 1)
        for d in detections:
            bx0, by0, bx1, by1 = (int(v) for v in d.box)
            cv2.rectangle(out, (bx0, by0), (bx1, by1), BOX_COLOR, 1)
            text = f"{piece_of(d.label).symbol()} {d.confidence:.2f}"
            cv2.putText(out, text, (bx0 + 2, by0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BOX_COLOR, 1)
        return out


def draw_pieces(view, probs, margin=0, human_side=chess.WHITE, wrong=()):
    """
    The most likely label of each square on a copy of a top-down view, with its confidence when below 0.9.
    margin: pixels of the view around the board, wrong: game squares to outline
    """

    out = view.copy()
    probs = probs.reshape(64, len(LABELS))
    for square in chess.SQUARES:
        x, y = square_origin(square)
        x, y = x + margin, y + margin
        best = int(np.argmax(probs[square]))
        if best:
            piece = piece_of(LABELS[best])
            ink, edge = ((255, 255, 255), (0, 0, 0)) if piece.color == chess.WHITE else ((0, 0, 0), (255, 255, 255))
            cv2.putText(out, piece.symbol(), (x + 20, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, edge, 5)
            cv2.putText(out, piece.symbol(), (x + 20, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, ink, 2)
        if probs[square, best] < 0.9:
            cv2.putText(out, f"{probs[square, best]:.2f}", (x + 30, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        if game_square(square, human_side) in wrong:
            cv2.rectangle(out, (x + 2, y + 2), (x + 61, y + 61), (0, 0, 255), 3)
    return out
