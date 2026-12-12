"""
Piece recognition: a MobileNetV3-small classifies each square crop (see dataset.py) as empty or one of 12 pieces.

The labels are the folder names of the dataset and are saved with the weights.
"""

import logging
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
import torchvision

from chessbot import config
from chessbot.vision.recognition.dataset import label_of

log = logging.getLogger(__name__)

MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization
STD = [0.229, 0.224, 0.225]


def make_model(num_labels, pretrained=False):
    weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = torchvision.models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_labels)
    return model


def to_tensor(image):
    # BGR image to normalized RGB tensor, as in training
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float()


class PieceRecognizer:

    def __init__(self, path=config.MODEL_FILE):
        if not Path(path).exists():
            raise FileNotFoundError(f"No piece recognizer in {path}: train one, or make an untrained one to try things out (see the README)")
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("untrained"):
            log.warning("The piece recognizer is untrained, its predictions are random and no move will be confirmed")
        self.labels = checkpoint["labels"]
        self.model = make_model(len(self.labels))
        self.model.load_state_dict(checkpoint["weights"])
        self.model.eval()

    def predict(self, images):
        # {square: image} -> {square: {label: probability}}
        batch = torch.stack([to_tensor(images[sq]) for sq in chess.SQUARES])
        with torch.no_grad():
            probs = torch.softmax(self.model(batch), dim=1).numpy()
        return {sq: dict(zip(self.labels, probs[i].tolist())) for i, sq in enumerate(chess.SQUARES)}
    
    def yesman(self, images, board, confidence=0.99):
        # Mockup of predict: the piece of board on each square gets confidence, the other labels share the rest
        rest = (1 - confidence) / (len(self.labels) - 1)
        probs = {}
        for sq in chess.SQUARES:
            current = label_of(board.piece_at(sq))
            probs[sq] = {label: confidence if label == current else rest for label in self.labels}
        return probs
