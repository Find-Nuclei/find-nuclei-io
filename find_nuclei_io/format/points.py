"""Write single transcripts as tiles at several densities, for a viewer that reads only what is on screen."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..model import PointTable
from .schemas import POINTS_DESCRIPTOR, POINTS_FILE, POINTS_SCHEMA

# Transcripts a tile holds on average; a tile is one row group, so one small read.
PER_TILE = 50_000
# Each level holds one in this many of the level before, and the last one no more than SMALL.
STEP = 4
SMALL = 60_000

SCHEMA = pa.schema([("x", pa.float32()), ("y", pa.float32()), ("gene", pa.int32())])


def write_points(folder: Path, table: PointTable, progress=None) -> dict:
    """Write one set of transcripts: `points.parquet` and its descriptor `points.json`.

    The table holds every level, one after the other. Level 0 has all the transcripts; each level after it every
    fourth of the one before, in the store's order, so the same store always gives the same file.

    Args:
        folder (Path): The folder to create.
        table (PointTable): The transcripts, in the image's pixels.
        progress (Callable[[int, int], None] | None): Called with the rows written and all of them.

    Returns:
        dict: The descriptor, as written.
    """
    folder.mkdir(parents=True)
    n = len(table.x)
    steps = [1]
    while n / steps[-1] > SMALL:
        steps.append(steps[-1] * STEP)
    total = sum(-(-n // every) for every in steps)
    levels, start = [], 0
    with pq.ParquetWriter(
        folder / POINTS_FILE,
        SCHEMA,
        compression="zstd",
        use_dictionary=["gene"],
        use_byte_stream_split=["x", "y"],
        write_statistics=False,
    ) as writer:
        for every in steps:
            level, order, bounds = _tiles(table.x[::every], table.y[::every], start)
            x, y, gene = (column[::every][order] for column in (table.x, table.y, table.gene))
            for a, b in zip(bounds[:-1], bounds[1:]):
                part = pa.table([x[a:b], y[a:b], gene[a:b]], schema=SCHEMA)
                writer.write_table(part, row_group_size=b - a)
                if progress:
                    progress(start + int(b), total)
            levels.append({"every": every, **level})
            start += len(x)
    doc = {
        "$schema": POINTS_SCHEMA,
        "version": 1,
        "kind": "points",
        "path": POINTS_FILE,
        "source": table.source,
        "count": n,
        **({"minQuality": table.min_quality} if table.min_quality is not None else {}),
        "size": table.size,
        "genes": table.genes,
        "levels": levels,
    }
    # Reason: not indented; a large run lists a thousand tiles of four numbers.
    (folder / POINTS_DESCRIPTOR).write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def _tiles(x: np.ndarray, y: np.ndarray, start: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Cut a level into square tiles.

    Args:
        x (np.ndarray): The places along X.
        y (np.ndarray): The places along Y.
        start (int): The level's first row in the file.

    Returns:
        tuple[dict, np.ndarray, np.ndarray]: The level's `origin`, `side` and `tiles` ([column, row, first row,
            count]); the order that sorts its points by tile; where each tile begins in that order, and the end.
    """
    left, top = float(x.min()), float(y.min())
    width, height = float(x.max()) - left, float(y.max()) - top
    side = max((max(width * height, 1.0) / max(1.0, len(x) / PER_TILE)) ** 0.5, 1.0)
    # Reason: points along one line have no area; the tiles then follow the line's length.
    side = max(side, max(width, height) / 1000)
    across = int(width // side) + 1
    tile = ((y - top) // side).astype(np.int64) * across + ((x - left) // side).astype(np.int64)
    order = np.argsort(tile, kind="stable")
    ids, first = np.unique(tile[order], return_index=True)
    bounds = np.append(first, len(x))
    tiles = [
        [int(t % across), int(t // across), start + int(a), int(b - a)]
        for t, a, b in zip(ids, bounds[:-1], bounds[1:])
    ]
    return {"origin": [left, top], "side": side, "tiles": tiles}, order, bounds
