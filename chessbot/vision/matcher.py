"""
Finds the legal move that explains what the camera sees.

The recognizer tells how likely each piece is on each square. We compare that with the position we expect (nobody has
moved yet) and with the position after each legal move. To confirm one of them, the most likely piece must be the right one
on every single square.

If none of them fits, we take the one that comes closest and report the squares that differ. Captures, castling, en passant
and promotions work without any special treatment, since they are legal moves like the others.
"""

from dataclasses import dataclass, field

import chess
import numpy as np

from chessbot.vision.board import LABELS, label_of


@dataclass
class Match:
    move: chess.Move = None  # None if we found no move
    wrong: list = field(default_factory=list)  # squares that don't look as they should
    expected: chess.Board = None  # the position we compared the camera with


def labels_of(position):
    # For each python-chess square, the index in LABELS of what is on it
    return np.array([LABELS.index(label_of(position.piece_at(sq))) for sq in chess.SQUARES])


def position_after(board, move):
    after = board.copy(stack=False)
    after.push(move)
    return after


def match_move(board, probs):
    # board is the position we know about, and someone may have just played a move from there
    # probs is a (64, 13) matrix with the confidence of each label on each square of the game
    seen = probs.argmax(axis=1)
    candidates = [(None, board)] + [(move, position_after(board, move)) for move in board.legal_moves]
    labels = [labels_of(position) for _, position in candidates]
    for (move, position), expected in zip(candidates, labels):
        if (expected == seen).all():
            return Match(move, [], position)

    # Nothing fits, so take the position that comes closest and report what differs from it
    log_probs = np.log(probs + 1e-9)
    scores = [log_probs[np.arange(64), expected].sum() for expected in labels]
    best = int(np.argmax(scores))
    wrong = [int(sq) for sq in np.nonzero(labels[best] != seen)[0]]
    return Match(None, wrong, candidates[best][1])
