"""
Finds the legal move that explains what the camera sees. It must pass both checks:
- detection: the pieces that appeared and vanished are those it moves (see detection/detector.py)
- recognition: the recognized pieces match the position after the move

If none passes, the squares that look wrong are reported.
"""

import math
from dataclasses import dataclass, field

import chess

from chessbot.vision.detection.detector import Fit, fit, wrong_squares
from chessbot.vision.recognition.dataset import label_of


@dataclass
class Match:
    move: chess.Move = None  # None if no move found
    wrong: list = field(default_factory=list)  # squares that don't match the expected position
    expected: chess.Board = None  # position the camera was compared with
    fit: Fit = None  # detection fit of the move, or of no new move


def position_after(board, move):
    after = board.copy()
    after.push(move)
    return after


def wrong_pieces(position, probs):
    # Squares where the position's piece is not among the most likely recognized ones
    return [sq for sq in chess.SQUARES if probs[sq].get(label_of(position.piece_at(sq)), 0) < max(probs[sq].values())]


def recognition_score(position, probs):
    # Log-probability of the recognized pieces given the position
    return sum(math.log(probs[sq].get(label_of(position.piece_at(sq)), 0) + 1e-9) for sq in chess.SQUARES)


def match_move(board, changes, probs, unseen=0):
    # board: the expected position, a new move may have been played on top of it
    # changes: what appeared and vanished since the reference frame
    # unseen: how many of its last moves the reference frame doesn't show yet (the robot's), they must have been played
    seen = board.copy()
    moves = [seen.pop() for _ in range(unseen)][::-1]  # seen is now the reference frame's position

    none = fit(changes, seen, moves)
    if none.fits:
        return Match(None, wrong_pieces(board, probs), board, none)  # no new move

    fits = [fit(changes, seen, moves + [m]) for m in board.legal_moves]
    fits = [f for f in fits if f.fits]
    if not fits:
        return Match(None, wrong_squares(changes, seen, moves), board, none)  # no legal move explains the changes

    # Pick the candidate that best fits the recognition (e.g. the promotion piece), then the one the camera saw best
    best = max(fits, key=lambda f: (recognition_score(position_after(board, f.moves[-1]), probs), -f.unseen))
    expected = position_after(board, best.moves[-1])
    wrong = wrong_pieces(expected, probs)
    return Match(None if wrong else best.moves[-1], wrong, expected, best)
