"""Generate a black and white checkerboard image and save it as a print-ready A4 PDF"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Physical layout, all lengths in millimetres
PAGE_W_MM, PAGE_H_MM = 210, 297  # A4 portrait
CELL_MM = 25
COLS, ROWS = 8, 8  # chessboard, 120 x 120 mm centred on the page
BORDER_MM = 0  # black frame drawn outside the board
LABEL_MM = 3.5  # height of the coordinate labels (A-H, 1-8)
LABEL_PAD_MM = 2.5  # distance of the labels from the cell edges

# Raster resolution: 20 px/mm (508 dpi) keeps every cell an exact 300 x 300 px block
PX_PER_MM = 20
DPI = PX_PER_MM * 25.4

OUT_DIR = Path(__file__).parent
CAPTION = f"Cell size {CELL_MM} mm x {CELL_MM} mm  -  print at 100% / Actual size, no scaling"


def find_font(size_px):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size_px)
    return ImageFont.load_default(size=size_px)


def main():
    page_w, page_h = PAGE_W_MM * PX_PER_MM, PAGE_H_MM * PX_PER_MM
    cell = CELL_MM * PX_PER_MM
    board_w, board_h = COLS * cell, ROWS * cell
    x0, y0 = (page_w - board_w) // 2, (page_h - board_h) // 2

    img = Image.new("L", (page_w, page_h), 255)
    draw = ImageDraw.Draw(img)

    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 1:  # top-left white, so each player has a light square on their right as in chess
                x, y = x0 + c * cell, y0 + r * cell
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=0)

    # Frame around the board: rectangle outlines grow inwards, so pad the box by the border width
    border = BORDER_MM * PX_PER_MM
    if border:
        draw.rectangle(
            [x0 - border, y0 - border, x0 + board_w - 1 + border, y0 + board_h - 1 + border],
            outline=0,
            width=border,
        )

    # Coordinates inside the edge cells, as on online boards: on A4 there is no room left and right of the board.
    # Labels hug the outer edge of the board, away from the inner corners used for the camera calibration.
    # Text is white on dark cells and black on light ones.
    # Together with the black frame the labels make the camera calibration unreliable: use BORDER_MM = 0 with them
    label_font = find_font(int(LABEL_MM * PX_PER_MM))
    pad = int(LABEL_PAD_MM * PX_PER_MM)
    for r in range(ROWS):  # rank numbers in the left column, 1 at the bottom
        dark = r % 2 == 1
        draw.text((x0 + pad, y0 + r * cell + pad), str(ROWS - r), fill=255 if dark else 0, font=label_font, anchor="lt")
    for c in range(COLS):  # file letters in the bottom row, A on the left
        dark = (ROWS - 1 + c) % 2 == 1
        x, y = x0 + (c + 1) * cell - pad, y0 + board_h - pad
        draw.text((x, y), chr(ord("A") + c), fill=255 if dark else 0, font=label_font, anchor="rb")

    # Caption below the board, centred in the bottom margin but never more than 10 mm away
    font = find_font(int(2.5 * PX_PER_MM))
    caption_y = y0 + board_h + min((page_h - y0 - board_h) // 2, 10 * PX_PER_MM)
    draw.text((page_w // 2, caption_y), CAPTION, fill=0, font=font, anchor="mm")

    img = img.point(lambda v: 255 if v >= 128 else 0).convert("1")

    # img.save(OUT_DIR / "chessboard.png", dpi=(DPI, DPI))
    img.save(OUT_DIR / "chessboard.pdf", resolution=DPI)
    print(f"Board: {COLS} x {ROWS} cells, {board_w / PX_PER_MM:g} x {board_h / PX_PER_MM:g} mm on A4")


if __name__ == "__main__":
    main()
