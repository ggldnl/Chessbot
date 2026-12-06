"""
Plays moves on the physical board with the arm.

A chess move becomes a list of pick-and-places (captures, castling, en passant and promotions need more
than one), then the arm performs them. For now the arm is not connected: the actions are only logged,
and they are done by hand.
"""

import logging

import chess

log = logging.getLogger(__name__)

OUT = "out"  # off-board area where captured pieces are dropped
RESERVE = "reserve"  # off-board spot holding a spare queen for promotions


def plan(board, move):
    # The (from, to) pick-and-places of a move, board is the position before the move
    frm = chess.square_name(move.from_square)
    to = chess.square_name(move.to_square)
    actions = []

    if board.is_en_passant(move):
        captured = move.to_square + (-8 if board.turn == chess.WHITE else 8)
        actions.append((chess.square_name(captured), OUT))
    elif board.is_capture(move):
        actions.append((to, OUT))

    if move.promotion:
        actions.append((frm, OUT))
        actions.append((RESERVE, to))
    else:
        actions.append((frm, to))

    if board.is_castling(move):
        rank = "1" if board.turn == chess.WHITE else "8"
        if board.is_kingside_castling(move):
            actions.append(("h" + rank, "f" + rank))
        else:
            actions.append(("a" + rank, "d" + rank))

    return actions


class Manipulator:

    def __init__(self, board, wrist_camera=None):
        self.board = board  # only read: the game loop pushes the move once it is played
        self.wrist_camera = wrist_camera  # None while it is not connected

    def play(self, move):
        # Play a move on the physical board, the game board must still be at the position before it
        for frm, to in plan(self.board, move):
            self.pick_and_place(frm, to)

    def pick_and_place(self, frm, to):
        # Placeholder for the real arm: for now the move is done by hand
        log.info("ROBOT (by hand for now): pick %s -> place %s", frm, to)
