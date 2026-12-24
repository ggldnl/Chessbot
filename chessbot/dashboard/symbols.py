"""
Chess symbols on camera images, the same as on the dashboard's boards, filled white or black.

OpenCV cannot draw them: they come from a font with Pillow. static/fonts/chess_symbols.ttf is DejaVu Sans cut
down to the six symbols (DejaVu fonts license, in the file), so it is there also where no font is installed.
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
COLORS = {chess.WHITE: ((255, 255, 255), (17, 17, 17)), chess.BLACK: ((22, 27, 34), (200, 200, 200))}  # fill and outline, RGB


@functools.cache
def has_font():
    if not FONT.exists():
        log.warning("No font with the chess symbols (%s): the pieces are drawn as letters", FONT)
    return FONT.exists()


@functools.lru_cache(maxsize=128)
def symbol(piece, size):
    # The symbol of a piece size pixels high, as (BGR image, alpha 0-1), drawn once
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(FONT), size)
    fill, outline = COLORS[piece.color]
    image = Image.new("RGBA", (size + 4, size + 4))
    ImageDraw.Draw(image).text(((size + 4) / 2, (size + 4) / 2), SYMBOLS[piece.piece_type], font=font, anchor="mm", fill=fill,
                               stroke_width=max(1, size // 20), stroke_fill=outline)
    rgba = np.asarray(image, np.float32)
    return rgba[:, :, 2::-1], rgba[:, :, 3:] / 255


def draw_piece(image, piece, centre, size):
    # The symbol of a piece centred on centre (pixels), on image in place
    if not has_font():
        draw_letter(image, piece, centre, size)
        return
    bgr, alpha = symbol(piece, size)
    h, w = alpha.shape[:2]
    x0, y0 = int(centre[0]) - w // 2, int(centre[1]) - h // 2
    # The part of the symbol inside the image
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + w, image.shape[1]), min(y0 + h, image.shape[0])
    if ix0 >= ix1 or iy0 >= iy1:
        return
    bgr, alpha = bgr[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0], alpha[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    region = image[iy0:iy1, ix0:ix1]
    region[:] = (region * (1 - alpha) + bgr * alpha).astype(np.uint8)
