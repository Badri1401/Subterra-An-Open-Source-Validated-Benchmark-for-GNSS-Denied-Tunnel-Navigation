#!/usr/bin/env python3
"""
PNG preview of the NEW single-tile bolt pocket pattern (per single.pdf).

Scope of this script (deliberate):
  * Reuses the concrete base + joint colours/sizes from make_wall_texture.py
    so the look matches the current MuJoCo tile.
  * Replaces the OLD 8 plain black bolt circles with 10 TRAPEZOIDAL POCKETS
    arranged around the tile perimeter, each containing a small bolt hole
    at its NARROW end (per the single.pdf shape).
  * Each pocket "wider at the base, narrower at the bolt end", with the
    narrow end pointing toward the tile centre (= toward the geometric
    centre of the rectangle).
  * Depth (~10 cm in real life) is faked here with a dark-to-darker
    gradient inside the trapezoid; this is only a 2D preview. Real
    geometry recess is a separate task.

Output: mujoco/extracted/wall_tile_preview.png
        (does NOT overwrite wall_texture.png used by MuJoCo)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR.parent / "extracted" / "wall_tile_preview.png"

# --------------------------------------------------------------
# Tile geometry — matches make_wall_texture.py exactly
# --------------------------------------------------------------
TILE_AXIS_M = 1.5  # W  (along tunnel axis)
TILE_PERIM_M = 3.0  # H  (around perimeter)
PIX_PER_M = 340
W_PIX = int(TILE_AXIS_M * PIX_PER_M)  # 510
H_PIX = int(TILE_PERIM_M * PIX_PER_M)  # 1020

BASE_RGB = (178, 178, 174)
JOINT_RGB = (95, 95, 92)
JOINT_PIX_AXIS = 6
JOINT_PIX_PERIM = 6

# --------------------------------------------------------------
# Pocket configuration  (HK MTR precast standard, per spec)
#
# Pocket SHAPE is a hexagon (per user-supplied reference 2026-05-27):
#
#      +----------------+    <- base edge (POCKET_BASE_M, top of shape)
#      |                |
#      |                |    <- straight vertical sides
#      |                |       (POCKET_STRAIGHT_FRAC * POCKET_LENGTH_M)
#      +\              /+
#        \            /      <- slanted sides converging to the tip
#         \          /
#          +--------+        <- tip edge (POCKET_TIP_M, where the bolt hole is)
#
# "Base" edge sits flush against the wall surface; "tip" edge is the
# deepest part (in 3D) and where the bolt hole opens. In the 2D texture
# we fake the depth with a dark gradient inside the polygon.
# --------------------------------------------------------------
POCKET_BASE_M = 0.16  # long parallel edge — flush with the wall surface
POCKET_TIP_M = 0.06  # short parallel edge — at the bolt end
POCKET_LENGTH_M = 0.14  # full length, base edge -> tip edge
POCKET_STRAIGHT_FRAC = 0.30  # fraction of the length that is straight-vertical
# before slanting in (the "neck" before the taper)
POCKET_DEPTH_M = 0.10  # real-world recess depth (faked via shading here)
BOLT_HOLE_DIAM_M = 0.030  # circular bolt hole at the tip

# Pocket shading
POCKET_BASE_RGB = (118, 118, 115)  # at the rim (slightly recessed)
POCKET_DEEP_RGB = (55, 55, 53)  # at the tip (deepest)
BOLT_HOLE_RGB = (15, 15, 15)  # the actual bolt eye

# --------------------------------------------------------------
# 10-pocket layout (all point toward tile centre)
#
# Image coords: x = axis (0..W_PIX, "horizontal" / 1.5 m wide),
#               y = perim (0..H_PIX, "vertical" / 3.0 m tall).
# Tile centre = (W_PIX/2, H_PIX/2).
#
# Five y-rows along the perimeter direction:
#   row 0: TOP edge       (2 pockets opening DOWNWARD = tip toward centre)
#   row 1: top side row   (2 side pockets, tip pointing horizontally inward)
#   row 2: middle side row(2 side pockets)
#   row 3: bottom side row(2 side pockets)
#   row 4: BOTTOM edge    (2 pockets opening UPWARD)
#
# Spacing (per user spec, single.pdf is "almost to scale"):
#   * top-edge -> top-side-row : SMALL gap
#   * between three side rows  : MEDIUM gap
#   * bottom-side-row -> bot.  : SMALL gap
#   * left vs right side pockets : MAX horizontal separation
# --------------------------------------------------------------

# Fractions of the tile perimeter (H) where each row sits — y centres.
# Symmetric about 0.5.  Small/medium/small spacing pattern.
EDGE_MARGIN_PERIM_FRAC = 0.07  # top/bottom EDGE pockets' centre y
SIDE_NEAR_EDGE_FRAC = 0.18  # top/bottom SIDE row's centre y (small gap to edge)
SIDE_MID_FRAC = 0.50  # middle SIDE row's centre y (medium gap above/below)

# Horizontal positions (axis direction) of left/right side pockets.
# Pockets sit close to the left/right edges of the tile (MAX horizontal sep).
SIDE_NEAR_AXIS_FRAC = 0.12  # side pocket centre x as frac of W
# Top/bottom EDGE pockets sit at quarters of W (two columns).
EDGE_COL_FRAC_LEFT = 0.28
EDGE_COL_FRAC_RIGHT = 0.72


# --------------------------------------------------------------
# Helpers
# --------------------------------------------------------------


def m_to_px_axis(m: float) -> int:
    return int(round(m / TILE_AXIS_M * W_PIX))


def m_to_px_perim(m: float) -> int:
    return int(round(m / TILE_PERIM_M * H_PIX))


def make_base_concrete(w: int, h: int) -> Image.Image:
    """Copy of the base from make_wall_texture.py."""
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 8.0, size=(h, w))
    low = rng.normal(0, 12.0, size=(h // 16, w // 16))
    low_img = Image.fromarray(low.astype(np.float32), mode="F").resize(
        (w, h), resample=Image.BICUBIC
    )
    low = np.asarray(low_img, dtype=np.float32)
    grain = np.clip(noise + low, -25, 25)
    base = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        base[:, :, c] = BASE_RGB[c] + grain
    base = np.clip(base, 0, 255).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")


def draw_joints(img: Image.Image) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    draw.rectangle([0, 0, w - 1, JOINT_PIX_AXIS - 1], fill=JOINT_RGB)
    draw.rectangle([0, h - JOINT_PIX_AXIS, w - 1, h - 1], fill=JOINT_RGB)
    draw.rectangle([0, 0, JOINT_PIX_PERIM - 1, h - 1], fill=JOINT_RGB)
    draw.rectangle([w - JOINT_PIX_PERIM, 0, w - 1, h - 1], fill=JOINT_RGB)


def _pocket_polygon(
    cx: float,
    cy: float,
    base_len_px: float,
    tip_len_px: float,
    length_px: float,
    straight_frac: float,
    tip_dir: tuple[float, float],
) -> list[tuple[float, float]]:
    """Return the 6 corner points of the hexagonal pocket shape.

    Vertices ordered around the polygon (CCW-ish in local frame):
        0: base-left           (top-left of the wide flat edge)
        1: base-right          (top-right of the wide flat edge)
        2: shoulder-right      (where vertical side turns into the slant)
        3: tip-right           (right corner of the narrow flat edge)
        4: tip-left            (left corner of the narrow flat edge)
        5: shoulder-left       (where slant becomes vertical again)

    cx, cy : pocket centre in image pixels.
    tip_dir : unit vector from BASE edge -> TIP edge (image coords).
    straight_frac : fraction of length that is the straight neck before slanting.
    """
    tx, ty = tip_dir
    # Perp (image-local "left/right" across the pocket).
    px, py = -ty, tx

    half_len = length_px / 2.0
    bh = base_len_px / 2.0
    th = tip_len_px / 2.0
    # Distance from base-edge along the length to the shoulder (start of slant).
    neck_len = length_px * straight_frac

    # Base-edge centre is OPPOSITE the tip direction.
    base_cx = cx - tx * half_len
    base_cy = cy - ty * half_len
    # Tip-edge centre is along tip_dir.
    tip_cx = cx + tx * half_len
    tip_cy = cy + ty * half_len
    # Shoulder centre = base_centre advanced by neck_len toward tip.
    sh_cx = base_cx + tx * neck_len
    sh_cy = base_cy + ty * neck_len

    return [
        (base_cx + px * bh, base_cy + py * bh),  # 0 base-left
        (base_cx - px * bh, base_cy - py * bh),  # 1 base-right
        (sh_cx - px * bh, sh_cy - py * bh),  # 2 shoulder-right (vertical drop)
        (tip_cx - px * th, tip_cy - py * th),  # 3 tip-right       (slanted in)
        (tip_cx + px * th, tip_cy + py * th),  # 4 tip-left
        (sh_cx + px * bh, sh_cy + py * bh),  # 5 shoulder-left
    ]


def _draw_pocket(img: Image.Image, cx: float, cy: float, tip_dir: tuple[float, float]) -> None:
    """Draw one trapezoidal pocket with depth shading + bolt hole at tip.

    cx, cy  : pocket centre in image pixels
    tip_dir : unit vector pointing from the pocket's BASE edge toward its TIP
              (i.e. toward the tile centre). +x = right(axis+),
              +y = down(perim+) in image coords.
    """
    # Use a tiny over-sampled mask layered onto img so the gradient looks smooth.
    base_px = m_to_px_axis(POCKET_BASE_M)  # treat as nominal — same on both axes
    tip_px = m_to_px_axis(POCKET_TIP_M)
    length_px = m_to_px_axis(POCKET_LENGTH_M)

    # 1. Render N concentric "depth steps" — each is a hexagon that has been
    #    shrunk toward the tip and shaded slightly darker. This produces a
    #    smooth gradient from POCKET_BASE_RGB at the rim to POCKET_DEEP_RGB at
    #    the tip, faking the recess.
    N = 14
    for i in range(N):
        t = i / (N - 1)  # 0 at rim, 1 at tip-most layer
        # Layer dimensions shrink toward the tip
        layer_base = base_px * (1.0 - 0.18 * t)
        layer_tip = tip_px * (1.0 - 0.05 * t)
        layer_len = length_px * (1.0 - 0.08 * t)
        # Layer centre shifts slightly toward the tip with depth
        shift = (length_px - layer_len) * 0.5 * 0.6
        lcx = cx + tip_dir[0] * shift
        lcy = cy + tip_dir[1] * shift
        # Colour blend
        rgb = tuple(
            int(round(POCKET_BASE_RGB[c] * (1 - t) + POCKET_DEEP_RGB[c] * t)) for c in range(3)
        )
        poly = _pocket_polygon(
            lcx, lcy, layer_base, layer_tip, layer_len, POCKET_STRAIGHT_FRAC, tip_dir
        )
        ImageDraw.Draw(img).polygon(poly, fill=rgb)

    # 2. Bolt hole circle at the TIP centre.
    tip_cx = cx + tip_dir[0] * (length_px / 2.0 - tip_px * 0.20)
    tip_cy = cy + tip_dir[1] * (length_px / 2.0 - tip_px * 0.20)
    hole_d = max(6, m_to_px_axis(BOLT_HOLE_DIAM_M))
    r = hole_d / 2.0
    ImageDraw.Draw(img).ellipse(
        [tip_cx - r, tip_cy - r, tip_cx + r, tip_cy + r],
        fill=BOLT_HOLE_RGB,
    )


def draw_pockets(img: Image.Image) -> None:
    w, h = img.size
    w / 2.0
    h / 2.0

    # Side pockets (6 total = 3 rows x 2 sides) -----------------------------
    # x position: near left or near right edge -> tip points horizontally inward
    side_x_left = SIDE_NEAR_AXIS_FRAC * w
    side_x_right = (1.0 - SIDE_NEAR_AXIS_FRAC) * w
    side_row_y_fracs = [SIDE_NEAR_EDGE_FRAC, SIDE_MID_FRAC, 1.0 - SIDE_NEAR_EDGE_FRAC]
    for yf in side_row_y_fracs:
        y = yf * h
        # Left-side pocket: tip points to the right (+x)
        _draw_pocket(img, side_x_left, y, tip_dir=(+1.0, 0.0))
        # Right-side pocket: tip points to the left (-x)
        _draw_pocket(img, side_x_right, y, tip_dir=(-1.0, 0.0))

    # Top-edge pockets (2) -- tip points DOWN (+y in image, toward centre) --
    top_y = EDGE_MARGIN_PERIM_FRAC * h
    _draw_pocket(img, EDGE_COL_FRAC_LEFT * w, top_y, tip_dir=(0.0, +1.0))
    _draw_pocket(img, EDGE_COL_FRAC_RIGHT * w, top_y, tip_dir=(0.0, +1.0))

    # Bottom-edge pockets (2) -- tip points UP (-y in image) ----------------
    bot_y = (1.0 - EDGE_MARGIN_PERIM_FRAC) * h
    _draw_pocket(img, EDGE_COL_FRAC_LEFT * w, bot_y, tip_dir=(0.0, -1.0))
    _draw_pocket(img, EDGE_COL_FRAC_RIGHT * w, bot_y, tip_dir=(0.0, -1.0))


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img = make_base_concrete(W_PIX, H_PIX)
    draw_joints(img)
    draw_pockets(img)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    img.save(OUT_PATH, format="PNG")
    print(
        f"Wrote {OUT_PATH}  "
        f"({W_PIX}x{H_PIX}px, tile = {TILE_AXIS_M:.2f} m axis x {TILE_PERIM_M:.2f} m perim, "
        f"10 trapezoidal pockets, pocket {POCKET_BASE_M * 100:.0f}->{POCKET_TIP_M * 100:.0f} cm x "
        f"{POCKET_LENGTH_M * 100:.0f} cm, bolt hole {BOLT_HOLE_DIAM_M * 100:.1f} cm)"
    )


if __name__ == "__main__":
    main()
