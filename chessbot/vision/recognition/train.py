"""
Trains the piece detector on the frames collected from the dashboard (see collect.py).

You can start it from the Recognition tab of the dashboard, or by hand. The Pi takes a long time to train, so you may want to
do it on a PC: copy SHOTS_DIR there, train, and copy the YOLO_MODEL folder back to the Pi. The settings are in config.py.

This is what happens:
1. we build the YOLO dataset from the shots. We crop each frame to the part where the pieces can be, as the recognizer
   does, and write a text file with the boxes of the pieces, which we compute from the geometry. We keep one position out
   of 5 aside, to test the model on positions it has never seen. If you have fewer than 5 we test it on the same frames
   it trains on: fine for trying things out, but don't trust the score. The dataset is built again every time, so if you
   change PIECES or BOX_MARGIN you just need to train again
2. we fine-tune yolo26n, the smallest YOLO26, already trained on COCO. Ultralytics prints the losses and the mAP after
   each epoch, and stops early if the mAP doesn't improve anymore. We keep its default augmentations. They include
   flipping the images left to right, which is fine since a mirrored piece is still the same piece
3. we export the best weights to NCNN, which is several times faster than PyTorch on the CPU of the Pi
4. we test the exported model the way the game uses it. On the frames we kept aside, we count how many pieces it finds on
   the right square, and how many it gets wrong (it sees a piece where there is none, or a different one)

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

CLASSES = LABELS[1:]  # what YOLO has to recognize: all the labels except "empty"
VAL_EVERY = 5  # one position out of 5 is kept for validation
MIN_BOX_PX = 4  # if the crop leaves less than this of a box, we skip it


def say(text):
    # The tag lets the dashboard tell our lines from those of the libraries (see trainer.py)
    print(f"[train] {text}", flush=True)


def position(shot):
    # What is on the board in a shot, as {square: label}
    return {sq: label_of(piece) for sq, piece in chess.Board(shot["fen"] + " w - - 0 1").piece_map().items()}


def split_positions(shots):
    # Pick the positions we keep for validation, or none if there are too few to spare. We go by position and not
    # by layout number: the same position may have been captured more than once, and if the model trained on one
    # of those captures, testing it on another would tell us nothing
    positions = list(dict.fromkeys(shot["fen"] for shot in shots))  # in the order they were first captured
    if len(positions) < VAL_EVERY:
        say(f"Warning: {len(positions)} different positions, fewer than {VAL_EVERY}: the model is measured on the frames it trains on")
        return set()
    return set(positions[VAL_EVERY - 1::VAL_EVERY])


def build_dataset(shots, val):
    # val holds the positions kept for validation. If it is empty we validate on the training frames
    dataset = config.YOLO_DATASET_DIR
    shutil.rmtree(dataset, ignore_errors=True)
    for split in ("train", "val"):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)

    for shot in shots:
        split = "val" if shot["fen"] in val else "train"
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


def print_epoch(trainer):
    # The dashboard reads this line to show the progress (see trainer.py)
    if trainer.epoch >= trainer.epochs:  # after the last epoch we are called once more, to test the best weights
        return
    say(f"Epoch {trainer.epoch + 1}/{trainer.epochs}, mAP {trainer.metrics.get('metrics/mAP50-95(B)', 0):.3f}")


def train():
    # Fine-tune the base model and return the path of the best weights
    config.YOLO_BASE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(config.YOLO_BASE_MODEL))  # the first time, it gets downloaded there
    model.add_callback("on_fit_epoch_end", print_epoch)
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
    # Export the weights to NCNN and put them in the YOLO_MODEL folder. The old model is kept next to it, as previous_...
    exported = YOLO(str(weights)).export(format="ncnn", imgsz=config.YOLO_IMAGE_SIZE)
    # Copying takes a while, so we do it in another folder and then just rename it. This way nobody can load a model that
    # is only half there
    new = config.YOLO_MODEL.with_name("new_" + config.YOLO_MODEL.name)
    shutil.rmtree(new, ignore_errors=True)
    shutil.copytree(exported, new)
    if config.YOLO_MODEL.exists():
        previous = config.YOLO_MODEL.with_name("previous_" + config.YOLO_MODEL.name)
        shutil.rmtree(previous, ignore_errors=True)
        config.YOLO_MODEL.rename(previous)
    new.rename(config.YOLO_MODEL)


def evaluate(shots, checkpoint):
    # Count how many pieces the model finds on the right square, and how many it gets wrong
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
        say(f"{shot['image']}: {right}/{len(truth)} pieces {errors}")
    say(f"Pieces found on their square: {found_right}/{pieces} ({found_right / max(pieces, 1):.1%})")
    say(f"False detections: {false} in {len(shots)} frames")


def main():
    shots = load_shots()
    if not shots:
        say(f"No shots in {config.SHOTS_DIR}: collect them from the dashboard")
        return
    val = split_positions(shots)
    build_dataset(shots, val)
    val_shots = [s for s in shots if s["fen"] in val] or shots
    say(f"{sum(s['fen'] not in val for s in shots)} training frames, {len(val_shots)} validation frames")

    export(train())
    say(f"Model saved in {config.YOLO_MODEL}")
    evaluate(val_shots, config.YOLO_MODEL)


if __name__ == "__main__":
    main()
