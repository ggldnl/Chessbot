"""
The board of the game. All the other blocks trust this one to know where the pieces are.

Only the game loop changes it, everyone else just reads it. The dashboard runs in another thread, so it reads a copy
made with snapshot().
"""

import threading

import chess


class GameBoard(chess.Board):
    """
    A python-chess board that other threads can read safely
    """

    def __init__(self, *args, **kwargs):
        self.lock = threading.RLock()  # this goes first, because super().__init__ calls reset() and that needs the lock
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
        # A copy that other threads can use freely
        with self.lock:
            return self.copy()
