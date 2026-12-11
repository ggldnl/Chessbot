"""
Lichess client for the Board API: seeks a game, follows it in the background, sends our moves.

Needs a token with the board:play and bot:play scopes, in config.py or in the LICHESS_TOKEN environment variable.
"""

import datetime
import logging
import os
import threading
import time

import berserk
import chess

from chessbot import config

log = logging.getLogger(__name__)


def seconds(value):
    # Lichess clocks arrive in milliseconds, berserk sometimes converts them to timedelta
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    return value / 1000


class Lichess:

    def __init__(self, board, opponent, minutes, increment, rated=False, computer_level=None):
        
        if opponent not in ("human", "computer"):
            raise ValueError(f'OPPONENT in config.py must be "human" or "computer", "{opponent}" was given')
        if opponent == "computer" and computer_level not in range(1, 9):
            raise ValueError(f'COMPUTER_LEVEL in config.py must be in range [1, 8], "{computer_level}" was given')

        token = config.LICHESS_TOKEN or os.environ.get("LICHESS_TOKEN")
        if not token:
            raise RuntimeError("No Lichess token: set LICHESS_TOKEN in config.py or in the environment")

        self.client = berserk.Client(berserk.TokenSession(token))
        self.board = board
        self.minutes = minutes
        self.increment = increment
        self.rated = rated
        self.computer_level = computer_level if opponent == "computer" else None  # None: a human opponent
        self.game_id = None
        self.color = None  # our color, once the game starts

        # The game as Lichess last sent it, kept up to date by the background thread
        self.moves = []  # all the moves of the game, as chess.Move
        self.status = None  # "started", "mate", "resign", "outoftime", ..., None before the game starts
        self.ended = False  # the game ended on Lichess
        self.clocks = None  # for the dashboard: {"white": seconds, "black": seconds, "running": bool, "at": time received}
        self.changed = threading.Condition()  # notified every time Lichess sends something new

    def start_game(self):
        """
        Start a game, return our color once it starts.
        Against a human seek an opponent: the seek request blocks until someone accepts, so it runs in the background while we wait for the gameStart event. Against the computer the challenge starts the game right away, with a random color, and it is not rated
        """
        self.moves, self.status, self.ended, self.clocks, self.color = [], None, False, None, None
        if self.computer_level is None:
            log.info("Looking for an opponent...")
            seek = threading.Thread(target=self.client.board.seek, args=(self.minutes, self.increment), kwargs={"rated": self.rated}, daemon=True)
            seek.start()
        else:
            log.info("Challenging the computer, level %d", self.computer_level)
            self.client.challenges.create_ai(level=self.computer_level, clock_limit=self.minutes * 60, clock_increment=self.increment)

        for event in self.client.board.stream_incoming_events():
            if event["type"] == "gameStart":
                self.game_id = event["game"]["gameId"]
                self.color = chess.WHITE if event["game"]["color"] == "white" else chess.BLACK
                break

        threading.Thread(target=self.read_game, daemon=True).start()
        log.info("Game started: https://lichess.org/%s, we play %s", self.game_id, chess.COLOR_NAMES[self.color])
        return self.color

    def read_game(self):
        # Background thread: keeps moves, status and clocks as Lichess sends them
        for event in self.client.board.stream_game_state(self.game_id):
            if event["type"] == "gameFull":
                event = event["state"]
            elif event["type"] != "gameState":
                continue  # chat, opponent gone, ...
            with self.changed:
                self.moves = [chess.Move.from_uci(uci) for uci in event["moves"].split()]
                self.status = event["status"]
                self.ended = event["status"] not in ("created", "started")
                self.clocks = {
                    "white": seconds(event["wtime"]),
                    "black": seconds(event["btime"]),
                    "running": not self.ended,
                    "at": time.time(),
                }
                self.changed.notify_all()

    def game_over(self):
        # The game ended on Lichess and its last move is on the game board too: the robot may still have to play it
        return self.ended and len(self.board.move_stack) >= len(self.moves)

    def wait_for_opponent_move(self):
        # The opponent's next move, waits until Lichess sends it. None if the game ends first
        with self.changed:
            self.changed.wait_for(lambda: len(self.moves) > len(self.board.move_stack) or self.ended)
            played = self.board.move_stack
            if self.moves[:len(played)] != played[:len(self.moves)]:
                raise RuntimeError(f"The game board and the Lichess game disagree: {played} vs {self.moves}")
            if len(self.moves) > len(played):
                return self.moves[len(played)]
            return None

    def make_move(self, move):
        # Send our move, before the game loop pushes it: it must be legal on the game board
        if move not in self.board.legal_moves:
            raise ValueError(f"{move.uci()} is not legal in {self.board.fen()}")
        self.client.board.make_move(self.game_id, move.uci())
