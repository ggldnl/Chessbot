"""
Trains the piece detector on the frames collected from the dashboard (see collect.py).

Run it on the PC: copy SHOTS_DIR there, then copy the YOLO_MODEL folder back to the Pi. Settings in config.py.

1. the YOLO dataset is built from the shots: each frame is cropped to the part where pieces on the board can be
   (as the recognizer does) and saved with a text file of its boxes, worked out from the geometry. Every 5th
   layout is kept aside to measure the model on layouts it never saw: with fewer than 5 layouts, to try things
   out, the model is measured on the frames it trains on. The dataset is rebuilt every time, so changing PIECES
   or BOX_MARGIN only needs a new training
2. yolo26n, the smallest YOLO26 pretrained on COCO, is fine-tuned on it. Ultralytics prints the losses and the
   mAP after each epoch, and stops early when the mAP stops improving. Its augmentations are the default ones:
   left-right flips are harmless, no piece changes label in a mirror
3. the best weights are exported to NCNN, which runs several times faster than PyTorch on the Pi's CPU
4. the exported model is measured as the game uses it: the pieces of the validation frames found on their
   square, and the false ones (a piece seen where there is none, or a different one)

Usage:
    python -m chessbot.vision.recognition.train
"""

import shutil

import chess
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from chessbot import config
from chessbot.vision.board import LABELS, label_of, piece_of
from chessbot.vision.calibration.calibration import Calibration
from chessbot.vision.recognition.collect import load_shots
from chessbot.vision.recognition.recognizer import Detector, Recognizer

CLASSES = LABELS[1:]  # the YOLO classes, all the pieces
VAL_EVERY = 5  # every 5th layout is for validation
MIN_BOX_PX = 4  # boxes cut to the crop narrower than this are left out


def position(shot):
    # {square: label} of the pieces in a shot
    return {sq: label_of(piece) for sq, piece in chess.Board(shot["fen"] + " w - - 0 1").piece_map().items()}


def split_layouts(shots):
    # The layouts kept for validation, none if there are too few to keep some aside
    layouts = sorted({shot["layout"] for shot in shots})
    if len(layouts) < VAL_EVERY:
        print(f"Warning: {len(layouts)} layouts, fewer than {VAL_EVERY}: the model is measured on the frames it trains on")
        return set()
    return set(layouts[VAL_EVERY - 1::VAL_EVERY])


def build_dataset(shots, val):
    # val: the layouts kept for validation, none to validate on the training frames
    dataset = config.YOLO_DATASET_DIR
    shutil.rmtree(dataset, ignore_errors=True)
    for split in ("train", "val"):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)

    for shot in shots:
        split = "val" if shot["layout"] in val else "train"
        calibration = Calibration.from_json(shot["camera"])
        frame = cv2.imread(str(config.SHOTS_DIR / shot["image"]))
        x0, y0, x1, y1 = calibration.crop_region()
        w, h = x1 - x0, y1 - y0
        lines = []
        for square, label in position(shot).items():
            bx0, by0, bx1, by1 = calibration.piece_box(square, piece_of(label).piece_type)
            bx0, bx1 = np.clip([bx0 - x0, bx1 - x0], 0, w)
            by0, by1 = np.clip([by0 - y0, by1 - y0], 0, h)
            if bx1 - bx0 < MIN_BOX_PX or by1 - by0 < MIN_BOX_PX:
                continue
            cx, cy = (bx0 + bx1) / 2 / w, (by0 + by1) / 2 / h
            lines.append(f"{CLASSES.index(label)} {cx:.6f} {cy:.6f} {(bx1 - bx0) / w:.6f} {(by1 - by0) / h:.6f}")
        stem = shot["image"].rsplit(".", 1)[0]
        cv2.imwrite(str(dataset / "images" / split / f"{stem}.jpg"), frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (dataset / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    val_dir = "images/val" if val else "images/train"
    (dataset / "data.yaml").write_text(f"path: {dataset.resolve()}\ntrain: images/train\nval: {val_dir}\nnames:\n{names}\n")


def train():
    # Fine-tunes the base model, returns the best weights
    config.YOLO_BASE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(config.YOLO_BASE_MODEL))  # downloaded there the first time
    model.train(
        data=str(config.YOLO_DATASET_DIR / "data.yaml"),
        epochs=config.TRAIN_EPOCHS,
        imgsz=config.YOLO_IMAGE_SIZE,
        batch=config.TRAIN_BATCH,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(config.YOLO_RUNS_DIR.resolve()),
        name="pieces",
        exist_ok=True,
        patience=20,
        plots=True,
    )
    return config.YOLO_RUNS_DIR / "pieces" / "weights" / "best.pt"


def export(weights):
    # The weights exported to NCNN, in the YOLO_MODEL folder
    exported = YOLO(str(weights)).export(format="ncnn", imgsz=config.YOLO_IMAGE_SIZE)
    shutil.rmtree(config.YOLO_MODEL, ignore_errors=True)
    shutil.copytree(exported, config.YOLO_MODEL)


def evaluate(shots, checkpoint):
    # Pieces of the shots found on their square, and false detections
    detector = Detector(checkpoint)
    found_right = pieces = false = 0
    for shot in shots:
        recognizer = Recognizer(Calibration.from_json(shot["camera"]), detector)
        probs, _ = recognizer.inference(cv2.imread(str(config.SHOTS_DIR / shot["image"])))
        seen = {sq: LABELS[i] for sq, i in enumerate(probs.reshape(64, len(LABELS)).argmax(axis=1)) if i}
        truth = position(shot)
        right = sum(seen.get(sq) == label for sq, label in truth.items())
        found_right, pieces, false = found_right + right, pieces + len(truth), false + sum(truth.get(sq) != label for sq, label in seen.items())
        wrong = [sq for sq in chess.SQUARES if seen.get(sq) != truth.get(sq)]
        errors = ", ".join(f"{chess.square_name(sq)} {truth.get(sq, 'empty')} as {seen.get(sq, 'empty')}" for sq in wrong)
        print(f"{shot['image']}: {right}/{len(truth)} pieces {errors}")
    print(f"Pieces found on their square: {found_right}/{pieces} ({found_right / max(pieces, 1):.1%})")
    print(f"False detections: {false} in {len(shots)} frames")


def main():
    shots = load_shots()
    if not shots:
        print(f"No shots in {config.SHOTS_DIR}: collect them from the dashboard")
        return
    val = split_layouts(shots)
    build_dataset(shots, val)
    val_shots = [s for s in shots if s["layout"] in val] or shots
    print(f"{sum(s['layout'] not in val for s in shots)} training frames, {len(val_shots)} validation frames")

    export(train())
    print(f"Model saved in {config.YOLO_MODEL}")
    evaluate(val_shots, config.YOLO_MODEL)


if __name__ == "__main__":
    main()
