"""
Collects labelled square images to train the piece recognizer.

Set up the position shown (in the terminal and on the dashboard), press Enter, and the camera takes a few pictures: every square is saved in data/pieces/<label>/ (DATASET_DIR), labelled with the piece the position has there. No manual labelling.

While it records, move the lights a bit or nudge the pieces within their squares: the more variety, the better the recognizer. Use many positions: every piece should appear on both light and dark squares, and next to tall pieces.

Usage:
    python -m chessbot.vision.recognition.collect                  # starting position
    python -m chessbot.vision.recognition.collect --random 12      # 12 random pieces on random squares
    python -m chessbot.vision.recognition.collect --fen "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"
    python -m chessbot.vision.recognition.collect --white          # white half of the starting position
    python -m chessbot.vision.recognition.collect --random 12 --black  # 12 random black pieces
"""

import argparse
import random
import time

import chess
import cv2

from chessbot import config
from chessbot.vision.camera import Camera
from chessbot.dashboard.dashboard import Dashboard
from chessbot.game.board import GameBoard
from chessbot.vision.board import warp
from chessbot.vision.calibration.homography import load_calibration
from chessbot.vision.recognition.dataset import label_of, square_images


def random_position(n, color=None):
    # n pieces taken from a full set (only color's pieces if given), on random squares
    pieces = [chess.Piece.from_symbol(s) for s in "KQRRBBNNPPPPPPPPkqrrbbnnpppppppp"]
    if color is not None:
        pieces = [piece for piece in pieces if piece.color == color]
    board = GameBoard(None)
    for piece, square in zip(random.sample(pieces, n), random.sample(chess.SQUARES, n)):
        board.set_piece_at(square, piece)
    return board


def remove_color(board, color):
    # Takes the pieces of color off the board
    for square, piece in board.piece_map().items():
        if piece.color == color:
            board.remove_piece_at(square)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--random", type=int, default=0, help="number of random pieces, instead of --fen")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--white", action="store_true", help="only white pieces")
    only.add_argument("--black", action="store_true", help="only black pieces")
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()

    color = chess.WHITE if args.white else chess.BLACK if args.black else None  # None: both colors
    if args.random > (16 if color is not None else 32):
        parser.error("--random: not that many pieces in the set")

    if args.random:
        board = random_position(args.random, color)
    else:
        board = GameBoard(args.fen)
        if color is not None:
            remove_color(board, not color)
    camera = Camera(config.TOP_CAMERA_INDEX)
    H = load_calibration()
    dashboard = Dashboard(board, top_camera=camera)
    dashboard.start()

    dashboard.status = "Set up this position, then press Enter in the terminal"
    print(board.unicode(empty_square="."))
    input("Set up this position and press Enter...")

    dashboard.status = "Taking pictures, vary the light a bit"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i in range(args.frames):
        top_down = warp(camera.grab(), H)
        for square, image in square_images(top_down).items():
            folder = config.DATASET_DIR / label_of(board.piece_at(square))
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{stamp}_{i:03d}_{chess.square_name(square)}.png"), image)
        print(f"Frame {i + 1}/{args.frames}")
        time.sleep(0.5)
    dashboard.status = "Done"
    print(f"Saved {args.frames * 64} images in {config.DATASET_DIR}")


if __name__ == "__main__":
    main()
