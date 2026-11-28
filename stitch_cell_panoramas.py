#!/usr/bin/env python3
"""Stitch explicitly selected microscopy Z-stack TIFFs and acquisition sidecars."""
from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

FLOOR = 256
UM_PER_M = 1e6
MIN_Z_STEP_M = 1e-6  # Historical fallback when the sidecar has no usable Z step.
MODES = ("legacy", "corrected")


@dataclass
class Tile:
    stack: np.ndarray
    x: float
    y: float
    z: float
    pixel_x: float
    pixel_y: float
    step: float


def read_tile(path: Path) -> Tile:
    stem = re.sub(r"_ch\d+$", "", path.stem, flags=re.IGNORECASE)
    sidecar = path.with_name(stem + ".txt")
    with sidecar.open(encoding="utf-8-sig") as stream:
        pairs = (line.split(":", 1) for line in stream if ":" in line)
        meta = {key.strip(): value.strip() for key, value in pairs}

    def number(key, default=None):
        value = meta.get(key) or default
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{sidecar.name}: missing or invalid {key}") from exc
        if not math.isfinite(value):
            raise ValueError(f"{sidecar.name}: non-finite {key}")
        return value

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if len(series.shape) not in (2, 3) or not series.axes.endswith("YX") or (
            len(series.shape) == 3 and series.axes[0] not in "ZIQ"
        ):
            raise ValueError(f"{path.name}: expected a grayscale YX image or ZYX stack")
        stack = series.asarray()
    if stack.ndim == 2:
        stack = stack[None, ...]
    if stack.dtype.kind != "u" or stack.dtype.itemsize != 2:
        raise ValueError(f"{path.name}: expected unsigned 16-bit pixels")
    px, py = number("XpixSize"), number("YpixSize")
    if min(px, py) <= 0:
        raise ValueError(f"{sidecar.name}: pixel size must be positive")
    return Tile(stack.astype(np.uint16, copy=False), number("Xpos"), number("Ypos"),
                number("Zpos", 0), px, py, abs(number("ZstepSize", 0)))


def background_map(projection: np.ndarray, block: int) -> np.ndarray:
    """Interpolate block-wise lower quartiles; sparse bright processes are excluded."""
    h, w = projection.shape
    ys = np.linspace(0, h, max(1, math.ceil(h / block)) + 1, dtype=int)
    xs = np.linspace(0, w, max(1, math.ceil(w / block)) + 1, dtype=int)
    grid = np.empty((len(ys) - 1, len(xs) - 1), dtype=np.float32)
    for iy, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for ix, (x0, x1) in enumerate(zip(xs, xs[1:])):
            grid[iy, ix] = np.percentile(projection[y0:y1, x0:x1], 25)
    cx = (xs[:-1] + xs[1:] - 1) / 2
    cy = (ys[:-1] + ys[1:] - 1) / 2
    horizontal = np.stack([np.interp(np.arange(w), cx, row) for row in grid])
    return np.stack([np.interp(np.arange(h), cy, col) for col in horizontal.T], axis=1).astype(np.float32)


def edge_weights(shape: tuple[int, int], feather: int) -> np.ndarray:
    y, x = (np.minimum(np.arange(n) + 1, n - np.arange(n)) for n in shape)
    return np.minimum(np.minimum(y[:, None], x[None, :]) / feather, 1).astype(np.float32)


def z_positions(tile: Tile) -> np.ndarray:
    indices = np.arange(len(tile.stack), dtype=np.float64) - ((len(tile.stack) - 1) / 2)
    return tile.z + indices * (tile.step or MIN_Z_STEP_M)


def z_slice(stack: np.ndarray, positions: np.ndarray, target: float) -> np.ndarray | None:
    if target < positions[0] or target > positions[-1]:
        return None
    pos = int(np.searchsorted(positions, target, side="left"))
    tol = max(1e-9, abs(float(positions[-1] - positions[0])) * 1e-9)
    if abs(float(positions[pos] - target)) <= tol or pos == 0:
        return stack[pos]
    lo, hi = float(positions[pos - 1]), float(positions[pos])
    if abs(target - lo) <= tol or abs(hi - lo) <= tol:
        return stack[pos - 1]
    alpha = (target - lo) / (hi - lo)
    return np.rint((1.0 - alpha) * stack[pos - 1].astype(np.float32)
                   + alpha * stack[pos].astype(np.float32)).astype(np.uint16)


def stitch(tiles: list[Tile], mode="legacy", background_block=64, feather=48):
    """Return a 2D Z-average mosaic, 3D mosaic and output Z step in metres."""
    if not tiles or mode not in MODES or background_block < 8 or feather < 1:
        raise ValueError("Use at least one tile, a valid mode, block >= 8, and feather >= 1")
    px, py = tiles[0].pixel_x, tiles[0].pixel_y
    if any(not (math.isclose(t.pixel_x, px, rel_tol=1e-6) and
                math.isclose(t.pixel_y, py, rel_tol=1e-6)) for t in tiles):
        raise ValueError("Tiles have different XY pixel sizes; resampling is not supported")
    max_x, max_y = max(t.x for t in tiles), max(t.y for t in tiles)
    offsets = [(round((max_y - t.y) / py), round((max_x - t.x) / px)) for t in tiles]
    projections = [t.stack.mean(axis=0).astype(np.uint16) for t in tiles]
    h = max(r + p.shape[0] for p, (r, c) in zip(projections, offsets))
    w = max(c + p.shape[1] for p, (r, c) in zip(projections, offsets))
    regions = [(slice(r, r + p.shape[0]), slice(c, c + p.shape[1]))
               for p, (r, c) in zip(projections, offsets)]
    corrected = mode == "corrected"
    backgrounds = [background_map(p, background_block) for p in projections] if corrected else None
    weights = [edge_weights(p.shape, feather) for p in projections] if corrected else None

    def blend(images):
        total = np.zeros((h, w), dtype=np.float32 if corrected else np.uint32)
        count = np.zeros((h, w), dtype=np.float32 if corrected else np.uint16)
        for i, (image, region) in enumerate(zip(images, regions)):
            if image is None:
                continue
            if corrected:
                # Apply one map to every depth, preserving the Z profile away from clipping.
                residual = (image.astype(np.float32) - backgrounds[i]) + FLOOR
                total[region] += residual * weights[i]
                count[region] += weights[i]
            else:
                total[region] += image
                count[region] += 1
        valid = count > 0
        out = np.zeros((h, w), dtype=np.uint16)
        if corrected:
            out[valid] = np.clip(np.rint(total[valid] / count[valid]), FLOOR, 65535).astype(np.uint16)
        else:
            out[valid] = total[valid] // count[valid]
        return np.flipud(out), bool(valid.any())

    mosaic, _ = blend(projections)
    positions = [z_positions(t) for t in tiles]
    step = min((t.step for t in tiles if t.step), default=MIN_Z_STEP_M)
    z_min = min(float(p[0]) for p in positions)
    z_max = max(float(p[-1]) for p in positions)
    volume = np.zeros((round((z_max - z_min) / step) + 1, h, w), dtype=np.uint16)
    acquired = []
    for i in range(len(volume)):
        # Native Z placement and uint16 interpolation follow the study implementation.
        target = z_min + i * step
        volume[i], covered = blend(z_slice(t.stack, p, target) for t, p in zip(tiles, positions))
        if covered:
            acquired.append(i)
    for i in set(range(len(volume))).difference(acquired):
        pos = np.searchsorted(acquired, i)
        lo, hi = acquired[max(0, pos - 1)], acquired[min(pos, len(acquired) - 1)]
        if lo == hi:
            volume[i] = volume[lo]
        else:
            alpha = (i - lo) / (hi - lo)
            volume[i] = np.rint((1.0 - alpha) * volume[lo].astype(np.float32)
                                + alpha * volume[hi].astype(np.float32)).astype(np.uint16)
    return mosaic, volume, step


def preview(image: np.ndarray) -> Image.Image:
    # Historical 0.1 / 99.9 percentile display stretch. TIFF pixels are not stretched.
    histogram = np.bincount(image.ravel(), minlength=65536).cumsum()
    lo = np.searchsorted(histogram, math.floor(image.size * .001))
    hi = np.searchsorted(histogram, max(0, math.ceil(image.size * .999) - 1))
    if hi <= lo:
        lo, hi = int(image.min()), int(image.max())
    if hi <= lo:
        return Image.fromarray(np.zeros_like(image, dtype=np.uint8))
    scaled = np.clip((image.astype(np.float32) - float(lo)) * (65535.0 / (hi - lo)), 0, 65535)
    return Image.fromarray((scaled.astype(np.uint16) / 257).astype(np.uint8))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", nargs="+", type=Path, help="selected TIFFs for one panorama")
    parser.add_argument("-o", "--output", required=True, type=Path, help="output directory")
    parser.add_argument("--mode", choices=MODES, default="legacy",
                        help="legacy (default), or local background subtraction + edge feathering")
    parser.add_argument("--background-block", type=int, default=64, metavar="PX",
                        help="corrected mode estimation block size (default: 64 px)")
    parser.add_argument("--feather", type=int, default=48, metavar="PX",
                        help="corrected mode overlap feather width (default: 48 px)")
    args = parser.parse_args(argv)
    prefix = "panorama" if args.mode == "legacy" else "panorama_corrected"
    p2, p3, png = [args.output / (prefix + suffix) for suffix in ("_2d.tiff", "_3d.tiff", "_preview.png")]
    try:
        if any(p.exists() for p in (p2, p3, png)):
            raise ValueError("An output already exists; choose an empty directory or remove it yourself")
        if len({p.resolve() for p in args.tiles}) != len(args.tiles):
            raise ValueError("A tile was selected more than once")
        tiles = [read_tile(p) for p in args.tiles]
        mosaic, volume, step = stitch(tiles, args.mode, args.background_block, args.feather)
        args.output.mkdir(parents=True, exist_ok=True)
        resolution = (1 / (tiles[0].pixel_x * UM_PER_M), 1 / (tiles[0].pixel_y * UM_PER_M))
        np.maximum(volume, FLOOR, out=volume)
        tifffile.imwrite(p2, np.maximum(mosaic, FLOOR), imagej=True, photometric="minisblack",
                         resolution=resolution, metadata={"axes": "YX", "unit": "um"})
        # Use ordinary TIFF for Fiji interoperability unless the offsets need 64 bits.
        big = volume.nbytes >= (1 << 32) - (1 << 25)
        tifffile.imwrite(p3, volume, imagej=True, bigtiff=big, photometric="minisblack",
                         resolution=resolution, metadata={"axes": "ZYX", "unit": "um",
                                                          "spacing": step * UM_PER_M})
        preview(mosaic).save(png)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    for path in (p2, p3, png):
        print(path)


if __name__ == "__main__":
    main()
