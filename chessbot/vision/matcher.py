"""
Decides which legal move explains what the camera sees.

The two vision methods each give a check, and a move must pass both:
- detection: the squares that changed since the last confirmed position must be the squares the move touches
- recognition: the recognized pieces must match the position after the move

If no legal move passes both checks, the squares that do not look as expected are reported.
"""

import math
from dataclasses import dataclass, field

import chess

from chessbot import config
from chessbot.vision.detection.changes import changed_squares
from chessbot.vision.recognition.dataset import label_of


@dataclass
class Match:
    move: chess.Move = None  # None: no move, or no convincing one
    wrong: list = field(default_factory=list)  # squares that do not look like the expected position
    expected: chess.Board = None  # the position the camera was compared with


def touched_squares(board, move):
    # Squares whose content changes when the move is played
    squares = {move.from_square, move.to_square}
    rank = chess.square_rank(move.from_square)
    if board.is_en_passant(move):
        squares.add(chess.square(chess.square_file(move.to_square), rank))
    if board.is_castling(move):
        if board.is_kingside_castling(move):
            squares |= {chess.square(7, rank), chess.square(5, rank)}
        else:
            squares |= {chess.square(0, rank), chess.square(3, rank)}
    return squares


def position_after(board, move):
    after = board.copy()
    after.push(move)
    return after


def wrong_pieces(position, probs):
    # Squares where the most likely recognized label is not the piece the position has there
    return [sq for sq in chess.SQUARES if max(probs[sq], key=probs[sq].get) != label_of(position.piece_at(sq))]


def recognition_score(position, probs):
    # How likely the recognized pieces are under this position (log-probability)
    return sum(math.log(probs[sq].get(label_of(position.piece_at(sq)), 0) + 1e-9) for sq in chess.SQUARES)


def match_move(board, changes, probs, already_changed=()):
    # board: the position the camera should show, unless a new move was played on top of it.
    # already_changed: squares of moves already on board that the reference frame does not show yet
    # (the robot's move): they must have changed, and a new move may follow them
    changed = changed_squares(changes)
    missing = set(already_changed) - changed
    if missing:
        return Match(None, sorted(missing), board)  # the robot's move is not done yet

    new = changed - set(already_changed)
    if not new:
        return Match(None, wrong_pieces(board, probs), board)  # no new move

    candidates = []
    for m in board.legal_moves:
        touched = touched_squares(board, m)
        if touched <= changed and len(new - touched) <= config.MAX_EXTRA_CHANGES:
            candidates.append(m)
    if not candidates:
        return Match(None, sorted(new), board)  # no legal move explains what changed

    # The candidate whose position best explains the recognized pieces, e.g. which piece a pawn promoted to
    best = max(candidates, key=lambda m: recognition_score(position_after(board, m), probs))

    expected = position_after(board, best)
    wrong = wrong_pieces(expected, probs)
    return Match(None if wrong else best, wrong, expected)
