"""
The game board: the single source of truth of the game, shared by every block.

Only the game loop (or the testbench) changes it. The other blocks hold a reference and only read it:
vision and manipulation from the same thread as the game loop, the dashboard from its own thread,
through snapshot().
"""

import threading

import chess


class GameBoard(chess.Board):
    """
    A python-chess board that can be read from another thread while the game loop changes it.
    """

    def __init__(self, *args, **kwargs):
        self.lock = threading.RLock()  # created first: chess.Board.__init__ already calls reset()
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
        # A copy to read from another thread
        with self.lock:
            return self.copy()
