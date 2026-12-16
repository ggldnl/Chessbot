"""
Finds the legal move that explains what the camera sees.

The recognizer gives the confidence of each label on each square. The candidates are the expected position
(no new move) and the position after each legal move: the most likely label of every square must be the piece
the candidate has there, or no move is confirmed. Then the squares that look wrong are reported, against the
candidate that fits the reading best. Captures, castling, en passant and promotions need no special handling.
"""

from dataclasses import dataclass, field

import chess
import numpy as np

from chessbot.vision.board import LABELS, label_of


@dataclass
class Match:
    move: chess.Move = None  # None if no move found
    wrong: list = field(default_factory=list)  # squares that don't match the expected position
    expected: chess.Board = None  # position the camera was compared with


def labels_of(position):
    # Index in LABELS of the piece on each square, by python-chess square
    return np.array([LABELS.index(label_of(position.piece_at(sq))) for sq in chess.SQUARES])


def position_after(board, move):
    after = board.copy(stack=False)
    after.push(move)
    return after


def match_move(board, probs):
    # board: the expected position, a new move may have been played on top of it
    # probs: (64, 13) confidence of each label, by game square
    seen = probs.argmax(axis=1)
    candidates = [(None, board)] + [(move, position_after(board, move)) for move in board.legal_moves]
    labels = [labels_of(position) for _, position in candidates]
    for (move, position), expected in zip(candidates, labels):
        if (expected == seen).all():
            return Match(move, [], position)

    # No candidate fits: report against the one the reading likes best
    log_probs = np.log(probs + 1e-9)
    scores = [log_probs[np.arange(64), expected].sum() for expected in labels]
    best = int(np.argmax(scores))
    wrong = [int(sq) for sq in np.nonzero(labels[best] != seen)[0]]
    return Match(None, wrong, candidates[best][1])
