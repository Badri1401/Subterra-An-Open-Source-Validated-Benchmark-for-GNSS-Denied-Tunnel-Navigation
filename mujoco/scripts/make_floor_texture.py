#!/usr/bin/env python3
"""Procedural shield-tunnel floor texture (concrete invert).

The LiDAR-derived `floor_reflectivity.png` had a bright half-circular
high-reflectivity feature (probably a metal/rail edge near the sensor)
that got tiled every 2 m, producing visible crescents on the floor.
This generator replaces it with a clean uniform concrete-grey tile
with subtle multi-octave noise — no large-scale features, no tiling
artefacts.

Tile size matches FLOOR_TILE_AXIS_M × FLOOR_TILE_WIDTH_M
(=2.0 × 2.0 m) baked into the mesh UVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR.parent / "extracted" / "floor_reflectivity.png"
BACKUP_PATH = SCRIPT_DIR.parent / "extracted" / "floor_reflectivity_lidar_backup.png"

# 512×512 texture, 2 m × 2 m tile -> 256 px / m. Plenty of detail.
SIZE = 512
# Base concrete grey (slightly warm, slightly darker than the wall so the
# floor reads as ground rather than another wall surface).
BASE_GREY = 142
NOISE_AMPLITUDE = 12  # very subtle variation


def fractal_noise(size: int, octaves: int = 4, persistence: float = 0.5) -> np.ndarray:
    """Tile-friendly multi-octave value noise in [0, 1]."""
    rng = np.random.default_rng(seed=42)
    out = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for o in range(octaves):
        f = 2**o
        # Low-resolution noise upsampled then bilinearly-tiled.
        small = rng.random((f * 2, f * 2)).astype(np.float32)
        # Tile by wrapping (so the resulting noise wraps around the texture)
        # — repeat the pattern so it tiles cleanly across borders.
        small_tiled = np.tile(small, (1, 1))
        # Resample to full size with bilinear interp via PIL
        img = Image.fromarray((small_tiled * 255).astype(np.uint8))
        img = img.resize((size, size), Image.BILINEAR)
        out += np.asarray(img, dtype=np.float32) / 255.0 * amp
        total_amp += amp
        amp *= persistence
    out /= total_amp
    return out


def make_floor_texture() -> Image.Image:
    noise = fractal_noise(SIZE, octaves=5, persistence=0.55)
    # Center noise around zero, scale to NOISE_AMPLITUDE
    n = (noise - noise.mean()) / (noise.std() + 1e-9)
    n = np.clip(n * NOISE_AMPLITUDE * 0.4, -NOISE_AMPLITUDE, NOISE_AMPLITUDE)
    rgb = np.full((SIZE, SIZE, 3), BASE_GREY, dtype=np.int32)
    # Slight warm tint: green channel a hair below red, blue lower still.
    tint = np.array([0, -2, -6], dtype=np.int32)
    rgb = rgb + tint[None, None, :]
    rgb = rgb + n[:, :, None].astype(np.int32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def main() -> None:
    # Back up the LiDAR-derived texture if not already saved
    if OUT_PATH.exists() and not BACKUP_PATH.exists():
        OUT_PATH.rename(BACKUP_PATH)
        print(f"Backed up LiDAR floor texture -> {BACKUP_PATH.name}")
    img = make_floor_texture()
    img.save(OUT_PATH)
    print(f"Wrote procedural floor texture: {OUT_PATH} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
