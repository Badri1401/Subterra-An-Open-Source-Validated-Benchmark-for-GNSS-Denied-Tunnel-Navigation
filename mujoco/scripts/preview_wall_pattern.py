#!/usr/bin/env python3
"""
PNG preview of the MULTI-TILE pattern (per united.pdf).

Real-life basis: each tile = one precast tunnel-lining segment with the
10-pocket hexagon pattern from single.pdf. Adjacent rings (= adjacent
COLUMNS in this image, along the tunnel axis) are STAGGERED so radial
joints don't form a continuous line up the bore -- the classic precast
running-bond pattern.

Specific stagger (per user reference united.pdf and 2026-05-27 spec):
  * MIDDLE column is offset DOWN by H/2 (half a tile in the perimeter
    direction). Its top-edge pockets therefore appear near the middle-
    side row of the left/right columns.
  * LEFT and RIGHT columns are offset UP by SIDE_NEAR_EDGE_FRAC * H
    (= 184 px = 0.18 H = the position of the TOP side-pocket row inside
    a tile). This makes the LEFT/RIGHT "top side pockets" land at canvas
    y=0, exactly aligned with the MIDDLE column's cropped MID side row
    (which also lands at y=0 via the +H/2 shift).
    Net effect: at every row that holds a centre-column side pocket,
    there's a left- and right-column side pocket at the same y level.
    "Centre side pockets are in line with the top side pockets" -- user.

Coordinate convention (matches preview_wall_tile.py and the MuJoCo
mesh UVs):
  * x axis of the image  = along the tunnel AXIS  (1 tile = 1.5 m)
  * y axis of the image  = around the PERIMETER   (1 tile = 3.0 m)
  * 1 column of tiles    = one ring (around the bore)
  * adjacent columns     = adjacent rings (along the tunnel)

Output: mujoco/extracted/wall_pattern_preview.png
        (does NOT overwrite wall_texture.png used by MuJoCo)
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from preview_wall_tile import (
    H_PIX,
    JOINT_PIX_PERIM,
    JOINT_RGB,
    SIDE_NEAR_EDGE_FRAC,
    W_PIX,
    draw_joints,
    draw_pockets,
    make_base_concrete,
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR.parent / "extracted" / "wall_pattern_preview.png"

# --------------------------------------------------------------
# Pattern layout
# --------------------------------------------------------------
N_COLS = 3  # rings shown side-by-side
N_ROWS = 4  # segments per ring shown vertically

# Centre-column offset DOWN by half a tile (the running-bond stagger).
CENTRE_OFFSET_PIX = H_PIX // 2

# Left/right columns offset UP by the position of their TOP SIDE pocket
# row inside one tile.  After this shift, the left/right TOP side pocket
# row sits at canvas y=0 -- the same y where the centre column's cropped
# (wrapped) MID side pocket row lands due to its +H/2 offset.
SIDE_NEAR_EDGE_PIX = int(round(SIDE_NEAR_EDGE_FRAC * H_PIX))
OUTER_OFFSET_PIX = -SIDE_NEAR_EDGE_PIX


# --------------------------------------------------------------
# Helpers
# --------------------------------------------------------------


def render_one_tile() -> Image.Image:
    img = make_base_concrete(W_PIX, H_PIX)
    draw_joints(img)
    draw_pockets(img)
    return img


def paste_column(
    canvas: Image.Image, tile: Image.Image, col: int, y_offset: int, canvas_h: int
) -> None:
    """Tile `tile` vertically in column `col`, starting at `y_offset` (may be
    negative). Tiles partially outside the canvas are cropped automatically.
    The pattern is periodic in H_PIX, so we iterate enough rows to cover the
    canvas regardless of offset sign.
    """
    x = col * W_PIX
    # Cover a row before y=0 (handles negative offsets / wrap from above) and
    # one past the canvas bottom.
    for row in range(-2, N_ROWS + 3):
        y = row * H_PIX + y_offset
        if y >= canvas_h:
            break
        if y + H_PIX <= 0:
            continue
        src_top = max(0, -y)
        src_bot = min(H_PIX, canvas_h - y)
        if src_bot <= src_top:
            continue
        cropped = tile.crop((0, src_top, W_PIX, src_bot))
        canvas.paste(cropped, (x, max(0, y)))


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    canvas_w = N_COLS * W_PIX
    canvas_h = (N_ROWS + 1) * H_PIX
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(80, 80, 80))

    tile = render_one_tile()

    for col in range(N_COLS):
        if col == 1:
            y_offset = CENTRE_OFFSET_PIX  # middle column: DOWN by H/2
        else:
            y_offset = OUTER_OFFSET_PIX  # left/right: UP by 0.18 H
        paste_column(canvas, tile, col, y_offset, canvas_h)

    # Thin grey rule along the column boundaries -- helps the eye see the
    # ring-to-ring joints. (In the real tunnel, the longitudinal joint
    # between adjacent rings is visible as a darker line.)
    draw = ImageDraw.Draw(canvas)
    for col in range(1, N_COLS):
        x = col * W_PIX
        draw.rectangle(
            [x - JOINT_PIX_PERIM // 2, 0, x + JOINT_PIX_PERIM // 2 - 1, canvas_h - 1],
            fill=JOINT_RGB,
        )

    canvas.save(OUT_PATH, format="PNG")
    print(
        f"Wrote {OUT_PATH}  "
        f"({canvas_w}x{canvas_h}px, {N_COLS} rings x ~{N_ROWS} segments, "
        f"centre offset +{CENTRE_OFFSET_PIX}px, outer offset {OUTER_OFFSET_PIX}px)"
    )


if __name__ == "__main__":
    main()
