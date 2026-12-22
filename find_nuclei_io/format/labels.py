"""Write a cell mask as an OME-Zarr 0.5 labels group with a pyramid, tile by tile."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import zarr

from ..model import MaskSource

CHUNK = 512
TILE = 4096  # a multiple of CHUNK, so every tile writes whole chunks
MIN_LEVEL_SIDE = 256
MAX_LEVELS = 8

TileProgress = Callable[[int, int], None]


def level_shapes(height: int, width: int) -> list[tuple[int, int]]:
    """The pyramid's level sizes: halved until a side would drop below `MIN_LEVEL_SIDE`.

    Args:
        height (int): Level-0 height.
        width (int): Level-0 width.

    Returns:
        list[tuple[int, int]]: (height, width) per level, level 0 first.
    """
    shapes = [(height, width)]
    while len(shapes) < MAX_LEVELS:
        h, w = shapes[-1]
        if min(h, w) // 2 < MIN_LEVEL_SIDE:
            break
        shapes.append(((h + 1) // 2, (w + 1) // 2))
    return shapes


def _tiles(height: int, width: int):
    """(y0, y1, x0, x1) of every tile, row by row."""
    for y0 in range(0, height, TILE):
        for x0 in range(0, width, TILE):
            yield y0, min(y0 + TILE, height), x0, min(x0 + TILE, width)


def multiscales(name: str, shapes: list[tuple[int, int]]) -> dict:
    """The `ome` attributes of the label image: axes, levels and their pixel transforms.

    Level n samples every 2^n-th pixel of level 0, so its scale is 2^n and its
    translation (2^n - 1) / 2 puts each pixel's centre where level 0 has it.

    Args:
        name (str): The mask's name.
        shapes (list[tuple[int, int]]): Level sizes from `level_shapes`.

    Returns:
        dict: The value of the label image's `ome` attribute.
    """
    datasets = []
    for level in range(len(shapes)):
        f = float(2**level)
        datasets.append(
            {
                "path": str(level),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [f, f]},
                    {"type": "translation", "translation": [(f - 1) / 2, (f - 1) / 2]},
                ],
            }
        )
    return {
        "version": "0.5",
        "multiscales": [
            {
                "name": name,
                "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                "datasets": datasets,
            }
        ],
        "image-label": {"version": "0.5"},
    }


def write_labels(folder: Path, mask: MaskSource, progress: TileProgress | None = None) -> None:
    """Write `folder` as a labels group holding `mask` with its pyramid.

    Memory stays at about one tile (4096 x 4096 uint32, 64 MB) whatever the image size.

    Args:
        folder (Path): The labels group to create.
        mask (MaskSource): The mask and its tile renderer.
        progress (TileProgress | None): Called with (tiles done, all tiles) of level 0.
    """
    shapes = level_shapes(mask.height, mask.width)
    group = zarr.open_group(folder, mode="w", zarr_format=3)
    group.attrs["ome"] = {"version": "0.5", "labels": [mask.name]}
    image = group.create_group(mask.name)
    image.attrs["ome"] = multiscales(mask.name, shapes)
    arrays = [
        image.create_array(str(i), shape=shape, chunks=(CHUNK, CHUNK), dtype="uint32", fill_value=0)
        for i, shape in enumerate(shapes)
    ]
    tiles = list(_tiles(mask.height, mask.width))
    for done, (y0, y1, x0, x1) in enumerate(tiles, start=1):
        arrays[0][y0:y1, x0:x1] = mask.render(y0, y1, x0, x1)
        if progress:
            progress(done, len(tiles))
    for level in range(1, len(shapes)):
        src, dst = arrays[level - 1], arrays[level]
        h, w = shapes[level]
        for y0, y1, x0, x1 in _tiles(h, w):
            # Reason: nearest sampling (every second pixel) keeps label values intact;
            # averaging would invent values that belong to no cell.
            dst[y0:y1, x0:x1] = np.asarray(src[2 * y0 : 2 * y1 : 2, 2 * x0 : 2 * x1 : 2])
