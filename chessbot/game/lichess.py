"""
Lichess client for the Board API: starts a game with the color we have on our side of the board,
follows it in the background, sends our moves.

Lichess keeps the colors of each account balanced: after a few more games against random opponents with one
color than with the other, a seek for that color is refused, with a message that tells which color to play.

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
        self.started = {}  # {game id: our color} of the games the event stream announced
        self.events = threading.Condition()  # notified every time a game is announced

        # The game as Lichess last sent it, kept up to date by the background thread
        self.moves = []  # all the moves of the game, as chess.Move
        self.status = None  # "started", "mate", "resign", "outoftime", ..., None before the game starts
        self.ended = False  # the game ended on Lichess
        self.clocks = None  # for the dashboard: {"white": seconds, "black": seconds, "running": bool, "at": time received}
        self.changed = threading.Condition()  # notified every time Lichess sends something new
        threading.Thread(target=self.read_events, daemon=True).start()

    def read_events(self):
        # Background thread: the games of the account. On connection Lichess announces the games in progress, then every new one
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
        # The games announced so far and those in progress, which the event stream may not have announced yet
        ongoing = {game["gameId"] for game in self.client.games.get_ongoing(count=50)}
        with self.events:
            return self.started.keys() | ongoing

    def wait_for_new_game(self, known, timeout=None):
        # The id of the first game announced that is not in known, None if none comes within timeout seconds
        with self.events:
            self.events.wait_for(lambda: self.started.keys() - known, timeout)
            new = self.started.keys() - known
            return new.pop() if new else None

    def start_game(self, color):
        """
        Start a game where we play color, return False if Lichess refuses it (the reason is logged).
        Against the computer the challenge starts the game right away, and it is not rated. Against a human
        the seek blocks until someone accepts it, and is made again when it expires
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
                game_id = self.wait_for_new_game(known, timeout=10)  # None: the seek expired
        else:
            log.info("Challenging the computer, level %d, playing %s", self.computer_level, chess.COLOR_NAMES[color])
            self.client.challenges.create_ai(
                level=self.computer_level, clock_limit=self.minutes * 60, clock_increment=self.increment, color=chess.COLOR_NAMES[color]
            )
            game_id = self.wait_for_new_game(known)

        if self.started[game_id] != color:
            raise RuntimeError(f"Lichess started https://lichess.org/{game_id} with us as {chess.COLOR_NAMES[self.started[game_id]]}, not {chess.COLOR_NAMES[color]}")
        self.game_id, self.color = game_id, color
        threading.Thread(target=self.read_game, daemon=True).start()
        log.info("Game started: https://lichess.org/%s, we play %s", self.game_id, chess.COLOR_NAMES[self.color])
        return True

    def abandon(self):
        # End the game in progress, if any: aborted while it still can be, resigned otherwise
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
