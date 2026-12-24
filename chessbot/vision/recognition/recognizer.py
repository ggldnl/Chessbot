"""
Recognizes which piece is on each square, with YOLO.

The Detector is the YOLO model itself. Given an image, it finds the pieces: for each one we get a box, a label and how sure
it is.

The Recognizer runs it on the part of the camera frame where the pieces can be, then decides which square each box belongs
to. The calibration tells which box a piece would have on every square, so we choose the square whose box overlaps ours the
most (as intersection over union). If the best overlap is still less than MIN_IOU we ignore the box: it's probably a piece
beside the board, or a hand. If two boxes with the same label end up on the same square, we keep the one YOLO is more sure
of.

In the end we get an 8 x 8 x 13 matrix, [rank, file, label], that says how likely each of board.LABELS is on each square. The
likelihood of a square being empty is one minus that of the most likely piece on it, then we scale everything to sum to 1.
The squares are named as in the calibration, with white on the human's side. If you reshape the matrix to (64, 13), you can
index it with the python-chess squares.
"""

from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np
from ultralytics import YOLO

from chessbot import config
from chessbot.vision.board import LABELS, piece_of
from chessbot.vision.recognition.collect import draw_letter

BOX_COLOR = (0, 255, 0)
CROP_COLOR = (255, 0, 255)
LABEL_COLOR = (90, 70, 50)  # background of the labels
LABEL_PX = 20  # how tall the labels are


@dataclass
class Detection:
    box: tuple  # x0, y0, x1, y1 in pixels
    label: str  # one of LABELS, but never "empty"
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
        # Find the pieces in an image, as a list of Detection
        result = self.model.predict(image, imgsz=config.YOLO_IMAGE_SIZE, conf=config.YOLO_CONFIDENCE, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        return [Detection(tuple(box), self.model.names[c], float(conf)) for box, c, conf in zip(boxes, classes, confidences)]


def iou(box, boxes):
    # How much a box overlaps each of the others, as intersection over union. boxes is an (n, 4) array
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
        # For each label, the box that piece would have on each of the 64 squares
        self.expected = {
            label: np.array([calibration.piece_box(sq, piece_of(label).piece_type) for sq in chess.SQUARES])
            for label in LABELS[1:]
        }

    def detect(self, frame):
        # Find the pieces in a camera frame. YOLO only sees a crop, so we move the boxes back to where they are in the frame
        x0, y0, x1, y1 = self.region
        detections = self.detector.inference(frame[y0:y1, x0:x1])
        for d in detections:
            d.box = (d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0)
        return detections

    def place(self, detections):
        # Put each detection on its square, and make the 8 x 8 x 13 matrix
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
        # From a camera frame to the 8 x 8 x 13 matrix. We also return the detections, so they can be drawn
        detections = self.detect(frame)
        return self.place(detections), detections


def draw_detections(frame, detections, crop, draw_piece=draw_letter):
    # Draw what YOLO found on a copy of a camera frame, along with the part of the image it looked at. To draw the
    # pieces we call draw_piece(image, piece, centre in pixels, size in pixels)
    out = frame.copy()
    x0, y0, x1, y1 = crop
    cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), CROP_COLOR, 1)
    boxes = [tuple(int(v) for v in d.box) for d in detections]
    for bx0, by0, bx1, by1 in boxes:
        cv2.rectangle(out, (bx0, by0), (bx1, by1), BOX_COLOR, 2)
    # We draw the labels after all the boxes, or some boxes would end up over them
    for d, (bx0, by0, _, _) in zip(detections, boxes):
        text = f"{d.confidence:.0%}"
        (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(by0 - LABEL_PX, 0)
        cv2.rectangle(out, (bx0 - 1, top), (bx0 + LABEL_PX + width + 4, top + LABEL_PX), LABEL_COLOR, -1)
        draw_piece(out, piece_of(d.label), (bx0 + LABEL_PX // 2, top + LABEL_PX // 2), LABEL_PX - 2)
        cv2.putText(out, text, (bx0 + LABEL_PX, top + LABEL_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
