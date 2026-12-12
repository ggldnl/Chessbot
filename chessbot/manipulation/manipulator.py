"""
Plays moves on the physical board with the arm.

A move becomes a list of pick-and-places, then the arm performs them.
The arm is not connected yet: the actions are only logged and done by hand.
"""

import logging

import chess

from chessbot import status

log = logging.getLogger(__name__)

OUT = "out"  # where captured pieces go
RESERVE = "reserve"  # spare queen for promotions


def plan(board, move):
    # (from, to) pick-and-places of a move, board is the position before it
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
        self.board = board  # read only, the game loop pushes the moves
        self.wrist_camera = wrist_camera  # None if not connected

    def play(self, move):
        # Play a move on the real board, before it is pushed on the game board
        actions = plan(self.board, move)
        # TODO real arm, for now the move is done by hand
        steps = ", then ".join(f"{frm} to {to}" for frm, to in actions)
        status.say(f"Robot's move {self.board.san(move)}: play it by hand, {steps}")
        for frm, to in actions:
            self.pick_and_place(frm, to)

    def pick_and_place(self, frm, to):
        # TODO real arm, for now the move is done by hand
        log.info("ROBOT (by hand for now): pick %s -> place %s", frm, to)
