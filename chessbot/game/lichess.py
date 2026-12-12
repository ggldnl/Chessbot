"""
Lichess Board API client: starts a game with our color, follows it in the background and sends our moves.

Lichess balances the colors of each account, so a seek for a color can be refused (the reason is logged).

Needs a token with the board:play and bot:play scopes, in config.py or in LICHESS_TOKEN.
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
    # Lichess sends milliseconds, berserk sometimes gives a timedelta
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
        self.computer_level = computer_level if opponent == "computer" else None  # None against a human
        self.game_id = None
        self.color = None  # our color once the game starts
        self.started = {}  # {game id: our color} of the announced games
        self.events = threading.Condition()  # notified when a game is announced

        # Game state, updated by the background thread
        self.moves = []  # list of chess.Move
        self.status = None  # "started", "mate", "resign", ..., None before the game
        self.ended = False  # game ended on Lichess
        self.clocks = None  # for the dashboard
        self.changed = threading.Condition()  # notified on every update
        threading.Thread(target=self.read_events, daemon=True).start()

    def read_events(self):
        # Background thread, gets the games in progress and every new one
        while True:
            try:
                for event in self.client.board.stream_incoming_events():
                    if event["type"] == "gameStart":
                        with self.events:
                            self.started[event["game"]["gameId"]] = chess.WHITE if event["game"]["color"] == "white" else chess.BLACK
                            self.events.notify_all()
            except Exception as error:
                log.warning("Lichess event stream lost (%s), reconnecting", error)
            time.sleep(5)

    def known_games(self):
        # Games already announced or in progress
        ongoing = {game["gameId"] for game in self.client.games.get_ongoing(count=50)}
        with self.events:
            return self.started.keys() | ongoing

    def wait_for_new_game(self, known, timeout=None):
        # First new game id not in known, None after timeout
        with self.events:
            self.events.wait_for(lambda: self.started.keys() - known, timeout)
            new = self.started.keys() - known
            return new.pop() if new else None

    def start_game(self, color):
        """
        Start a game playing color, False if Lichess refuses it.
        Against the computer it starts right away, against a human it waits for someone to accept
        """
        self.moves, self.status, self.ended, self.clocks, self.color, self.game_id = [], None, False, None, None, None
        known = self.known_games()
        if self.computer_level is None:
            log.info("Looking for an opponent, playing %s...", chess.COLOR_NAMES[color])
            game_id = None
            while game_id is None:
                try:
                    self.client.board.seek(self.minutes, self.increment, rated=self.rated, color=chess.COLOR_NAMES[color])
                except berserk.exceptions.ResponseError as error:
                    if error.status_code != 400:
                        raise
                    reason = error.cause.get("error") if isinstance(error.cause, dict) else None
                    log.warning("Lichess refused the game: %s", reason or error.message)
                    return False
                game_id = self.wait_for_new_game(known, timeout=10)  # None if the seek expired
                if game_id is None:
                    log.info("Nobody accepted the seek yet, seeking again")
        else:
            log.info("Challenging the computer, level %d, playing %s", self.computer_level, chess.COLOR_NAMES[color])
            self.client.challenges.create_ai(
                level=self.computer_level, clock_limit=self.minutes * 60, clock_increment=self.increment, color=chess.COLOR_NAMES[color]
            )
            log.info("Challenge sent, waiting for Lichess to start the game")
            game_id = self.wait_for_new_game(known)

        if self.started[game_id] != color:
            raise RuntimeError(f"Lichess started https://lichess.org/{game_id} with us as {chess.COLOR_NAMES[self.started[game_id]]}, not {chess.COLOR_NAMES[color]}")
        self.game_id, self.color = game_id, color
        threading.Thread(target=self.read_game, daemon=True).start()
        log.info("Game started: https://lichess.org/%s, we play %s", self.game_id, chess.COLOR_NAMES[self.color])
        return True

    def abandon(self):
        # Abort the current game if possible, resign otherwise
        if self.game_id is None or self.ended:
            return
        try:
            try:
                self.client.board.abort_game(self.game_id)
                log.info("Game aborted")
            except berserk.exceptions.ResponseError:
                self.client.board.resign_game(self.game_id)
                log.info("Game resigned")
        except Exception:
            log.exception("Could not abandon the game, end it on https://lichess.org/%s", self.game_id)

    def read_game(self):
        # Background thread, updates moves, status and clocks
        for event in self.client.board.stream_game_state(self.game_id):
            if event["type"] == "gameFull":
                event = event["state"]
            elif event["type"] != "gameState":
                continue  # chat, opponent gone, ...
            with self.changed:
                self.moves = [chess.Move.from_uci(uci) for uci in event["moves"].split()]
                self.status = event["status"]
                if not self.ended and event["status"] not in ("created", "started"):
                    log.info("Lichess ended the game: %s", event["status"])
                self.ended = event["status"] not in ("created", "started")
                self.clocks = {
                    "white": seconds(event["wtime"]),
                    "black": seconds(event["btime"]),
                    "running": not self.ended,
                    "at": time.time(),
                }
                self.changed.notify_all()

    def game_over(self):
        # Game ended and its last move is on the board too
        return self.ended and len(self.board.move_stack) >= len(self.moves)

    def wait_for_opponent_move(self):
        # Wait for the opponent's move, None if the game ends first
        with self.changed:
            self.changed.wait_for(lambda: len(self.moves) > len(self.board.move_stack) or self.ended)
            played = self.board.move_stack
            if self.moves[:len(played)] != played[:len(self.moves)]:
                raise RuntimeError(f"The game board and the Lichess game disagree: {played} vs {self.moves}")
            if len(self.moves) > len(played):
                return self.moves[len(played)]
            return None

    def make_move(self, move):
        # Send our move before the game loop pushes it
        if move not in self.board.legal_moves:
            raise ValueError(f"{move.uci()} is not legal in {self.board.fen()}")
        self.client.board.make_move(self.game_id, move.uci())
