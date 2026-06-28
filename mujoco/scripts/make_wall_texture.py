#!/usr/bin/env python3
"""
Shield-tunnel wall texture — 2-ring running-bond precast pattern.

What this generates: a periodic texture sized 3.0 m (axis) x 3.0 m (perim)
containing TWO segment rings side by side along U. With OpenGL GL_REPEAT
on the wall mesh (UV stride = 3.0 m on U via WALL_TILE_AXIS_M in
generate_mujoco_tunnel.py), the tunnel renders an A-B-A-B sequence of
rings along its length — the standard precast running-bond layout.

Per-segment pocket layout (the "A" / "B" tiles are the SAME tile, just
shifted vertically):
  * 10 hexagonal pockets per segment — 2 top edge, 2 bottom edge, 3 rows
    × 2 sides on the perimeter edges. All point toward the segment centre.
    Shape + dimensions come from the user-approved preview_wall_tile.py.

Ring-to-ring stagger (per user 2026-05-27 spec, validated in
wall_pattern_preview.png):
  * OUTER ring (left half of the 3.0 m texture):
        V offset = -SIDE_NEAR_EDGE_FRAC * H_PIX  (≈ -184 px, "UP")
    -> top-side pocket row sits at the texture V=0 boundary.
  * CENTRE ring (right half):
        V offset = +H_PIX / 2  (= +510 px, "DOWN")
    -> mid-side pocket row sits at the texture V=0 boundary too.
  Net: every centre-ring side-pocket row aligns vertically with an
  outer-ring side-pocket row. The radial joints (horizontal bands inside
  each ring) do NOT align across rings, giving the running-bond look.

Source of truth: preview_wall_tile.py defines the single-segment tile.
This script just composes two shifted copies into the 2-ring texture.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter
from preview_wall_tile import (
    H_PIX as RING_H_PIX,
)
from preview_wall_tile import (
    SIDE_NEAR_EDGE_FRAC,
    draw_joints,
    draw_pockets,
    make_base_concrete,
)
from preview_wall_tile import (
    TILE_AXIS_M as RING_AXIS_M,
)
from preview_wall_tile import (
    TILE_PERIM_M as RING_PERIM_M,
)
from preview_wall_tile import (
    W_PIX as RING_W_PIX,
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR.parent / "extracted" / "wall_texture.png"

# Texture spans 2 rings along the tunnel axis so the A-B stagger is the
# fundamental period. WALL_TILE_AXIS_M in generate_mujoco_tunnel.py must
# equal TEX_AXIS_M (= 2 * RING_AXIS_M) for the UVs to tile correctly.
TEX_W_PIX = RING_W_PIX * 2  # 1020 px
TEX_H_PIX = RING_H_PIX  # 1020 px
TEX_AXIS_M = RING_AXIS_M * 2  # 3.0 m
TEX_PERIM_M = RING_PERIM_M  # 3.0 m

# Per-ring V offsets — MUST match preview_wall_pattern.py.
OUTER_OFFSET_PIX = -int(round(SIDE_NEAR_EDGE_FRAC * RING_H_PIX))  # -184
CENTRE_OFFSET_PIX = RING_H_PIX // 2  # +510


def vshift(img: Image.Image, dy: int) -> Image.Image:
    """Cyclic vertical shift (wrap-around) of `img` by `dy` pixels.
    Positive dy moves pixels DOWN; negative moves UP. The shift is
    periodic so the returned image is V-periodic iff the input is.
    """
    w, h = img.size
    dy %= h
    if dy == 0:
        return img.copy()
    out = Image.new(img.mode, img.size)
    # Source rows [h-dy .. h)  ->  destination rows [0 .. dy)
    out.paste(img.crop((0, h - dy, w, h)), (0, 0))
    # Source rows [0 .. h-dy)  ->  destination rows [dy .. h)
    out.paste(img.crop((0, 0, w, h - dy)), (0, dy))
    return out


def render_single_ring() -> Image.Image:
    """One precast segment tile — concrete + joints + 10 hex pockets."""
    img = make_base_concrete(RING_W_PIX, RING_H_PIX)
    draw_joints(img)
    draw_pockets(img)
    return img


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    ring = render_single_ring()

    outer_ring = vshift(ring, OUTER_OFFSET_PIX)  # left half (rings 0, 2, 4, ...)
    centre_ring = vshift(ring, CENTRE_OFFSET_PIX)  # right half (rings 1, 3, 5, ...)

    canvas = Image.new("RGB", (TEX_W_PIX, TEX_H_PIX))
    canvas.paste(outer_ring, (0, 0))
    canvas.paste(centre_ring, (RING_W_PIX, 0))

    # Soften hole edges so they don't alias when minified at distance.
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.6))
    canvas.save(OUT_PATH, format="PNG")
    print(
        f"Wrote {OUT_PATH}  "
        f"({TEX_W_PIX}x{TEX_H_PIX}px, 2-ring tile = "
        f"{TEX_AXIS_M:.2f} m axis x {TEX_PERIM_M:.2f} m perim, "
        f"outer V-offset {OUTER_OFFSET_PIX}px, centre V-offset +{CENTRE_OFFSET_PIX}px)"
    )


if __name__ == "__main__":
    main()
