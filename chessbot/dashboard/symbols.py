"""
Draws the chess symbols on the camera images, so they look the same as on the boards of the dashboard.

OpenCV can't draw them, so we use Pillow and a font. The Pi may have no fonts installed, so we bring our own:
static/fonts/chess_symbols.ttf is DejaVu Sans with only the six symbols left in it (the DejaVu license is in the file).
"""

import functools
import logging
from pathlib import Path

import chess
import numpy as np

from chessbot.vision.recognition.collect import draw_letter

log = logging.getLogger(__name__)

FONT = Path(__file__).parent / "static/fonts/chess_symbols.ttf"
SYMBOLS = {chess.KING: "\u265a", chess.QUEEN: "\u265b", chess.ROOK: "\u265c", chess.BISHOP: "\u265d", chess.KNIGHT: "\u265e", chess.PAWN: "\u265f"}
COLORS = {chess.WHITE: ((255, 255, 255), (17, 17, 17)), chess.BLACK: ((22, 27, 34), (200, 200, 200))}  # inside and outline, in RGB


@functools.cache
def has_font():
    if not FONT.exists():
        log.warning("No font with the chess symbols (%s): the pieces are drawn as letters", FONT)
    return FONT.exists()


@functools.lru_cache(maxsize=128)
def symbol(piece, size):
    # Draw a symbol of the given size in pixels. Returns the image in BGR and its transparency, from 0 to 1. The results are
    # cached, so we only draw each symbol once
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(FONT), size)
    fill, outline = COLORS[piece.color]
    image = Image.new("RGBA", (size + 4, size + 4))
    ImageDraw.Draw(image).text(((size + 4) / 2, (size + 4) / 2), SYMBOLS[piece.piece_type], font=font, anchor="mm", fill=fill,
                               stroke_width=max(1, size // 20), stroke_fill=outline)
    rgba = np.asarray(image, np.float32)
    return rgba[:, :, 2::-1], rgba[:, :, 3:] / 255


def draw_piece(image, piece, centre, size):
    # Draw a piece on the image itself, centred on a point in pixels
    if not has_font():
        draw_letter(image, piece, centre, size)
        return
    bgr, alpha = symbol(piece, size)
    h, w = alpha.shape[:2]
    x0, y0 = int(centre[0]) - w // 2, int(centre[1]) - h // 2
    # Near the edges, only draw the part of the symbol that fits in the image
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + w, image.shape[1]), min(y0 + h, image.shape[0])
    if ix0 >= ix1 or iy0 >= iy1:
        return
    bgr, alpha = bgr[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0], alpha[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    region = image[iy0:iy1, ix0:ix1]
    region[:] = (region * (1 - alpha) + bgr * alpha).astype(np.uint8)
