"""
The game board, the single source of truth shared by every block.

Only the game loop (or the testbench) changes it, the others only read it.
The dashboard reads it from its own thread through snapshot().
"""

import threading

import chess


class GameBoard(chess.Board):
    """
    python-chess board that can be read safely from another thread.
    """

    def __init__(self, *args, **kwargs):
        self.lock = threading.RLock()  # before super().__init__, which calls reset()
        super().__init__(*args, **kwargs)

    def push(self, move):
        with self.lock:
            super().push(move)

    def pop(self):
        with self.lock:
            return super().pop()

    def reset(self):
        with self.lock:
            super().reset()

    def snapshot(self):
        # Copy for other threads
        with self.lock:
            return self.copy()
