"""Write cell tables as a Find Nuclei analytics run, all at once or not at all."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import RunExistsError
from ..model import CellTable, PointTable
from .labels import write_labels
from .manifests import bundle_manifest, expression_descriptor, producer, run_manifest
from .points import write_points
from .schemas import (
    EXPRESSION_DESCRIPTOR,
    EXPRESSION_FILE,
    EXPRESSION_ROW_GROUP_VALUES,
    LABEL_VALUE_COLUMN,
    LABELS_FOLDER,
    MEASUREMENTS_FILE,
    POINTS_FOLDER,
)

EXPRESSION_SCHEMA = pa.schema([("gene", pa.int32()), ("object_id", pa.int64()), ("value", pa.float32())])

# Called with (stage, done so far, total) as each stage advances.
Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class RunSummary:
    """What a write produced.

    Attributes:
        path (Path): The run folder.
        bytes_written (int): Total size of its files.
    """

    path: Path
    bytes_written: int


def write_run(
    dest: Path,
    tables: list[CellTable],
    *,
    replace: bool = False,
    progress: Progress | None = None,
    points: Iterable[PointTable] = (),
) -> RunSummary:
    """Write a run folder with one bundle per table.

    The run is written beside `dest` under a temporary name and moved into place at
    the end, so a stopped write never leaves half a run where a reader looks.

    Args:
        dest (Path): The run folder to create (for SpatialData, `<store>/find_nuclei`).
        tables (list[CellTable]): The cells, one bundle each.
        replace (bool): Replace a run already at `dest`.
        progress (Progress | None): Called as "mask" tiles and "genes" values are written; with several
            tables, as "tables" are; as "points" are.
        points (Iterable[PointTable]): The transcripts, a folder each.

    Returns:
        RunSummary: Where the run is and how large it is.

    Raises:
        RunExistsError: `dest` exists and `replace` is false.
    """
    if dest.exists() and not replace:
        raise RunExistsError(
            f"{dest} already holds a run. Run the command again with --replace to make a new one."
        )
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    made_by = producer()
    # Reason: a store with a mask per field of view has hundreds of tables; one bar counts them.
    each = progress if len(tables) == 1 else None
    for done, table in enumerate(tables, start=1):
        _write_bundle(tmp / table.bundle, table, made_by, each)
        if progress and each is None:
            progress("tables", done, len(tables))
    placed = []
    for at, table in enumerate(points, start=1):
        tick = (lambda done, total, at=at: progress(f"points{at}", done, total)) if progress else None
        path = f"{POINTS_FOLDER}/{at}"
        doc = write_points(tmp / path, table, tick)
        placed.append({"path": path, "images": table.images, "count": doc["count"]})
    _write_json(tmp / "manifest.json", run_manifest(tables, made_by, placed))
    if dest.exists():
        old = dest.with_name(dest.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        dest.rename(old)
        tmp.rename(dest)
        shutil.rmtree(old)
    else:
        tmp.rename(dest)
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    return RunSummary(path=dest, bytes_written=size)


def _write_bundle(folder: Path, table: CellTable, made_by: dict, progress: Progress | None) -> None:
    """Write one bundle: measurements, expression and their JSON."""
    folder.mkdir(parents=True)
    columns = {"object_id": pa.array(table.object_ids, type=pa.int64())}
    if table.label_values is not None:
        columns[LABEL_VALUE_COLUMN] = pa.array(table.label_values, type=pa.uint32())
    columns.update(table.columns)
    pq.write_table(pa.table(columns), folder / MEASUREMENTS_FILE, compression="zstd")
    if table.mask is not None:
        tick = (lambda done, total: progress("mask", done, total)) if progress else None
        write_labels(folder / LABELS_FOLDER, table.mask, tick)
    if table.expression is not None:
        _write_expression(folder / EXPRESSION_FILE, table, progress)
        _write_json(folder / EXPRESSION_DESCRIPTOR, expression_descriptor(table))
    _write_json(folder / "manifest.json", bundle_manifest(table, made_by))


def _write_expression(path: Path, table: CellTable, progress: Progress | None) -> None:
    """Write the gene-major expression table; a row group never splits a gene."""
    assert table.expression is not None
    total = table.expression.nonzero
    state = {"done": 0}
    with pq.ParquetWriter(path, EXPRESSION_SCHEMA, compression="zstd", write_statistics=True) as writer:
        pending: list[pa.RecordBatch] = []
        held = 0
        for batch in table.expression.batches():
            pending.append(batch)
            held += batch.num_rows
            if held >= EXPRESSION_ROW_GROUP_VALUES:
                _flush(writer, pending, held, total, progress, state)
                pending, held = [], 0
        if held:
            _flush(writer, pending, held, total, progress, state)


def _flush(writer, batches, held: int, total: int, progress: Progress | None, state: dict) -> None:
    """Write the held genes as one row group."""
    writer.write_table(pa.Table.from_batches(batches, EXPRESSION_SCHEMA), row_group_size=held)
    state["done"] += held
    if progress:
        progress("genes", state["done"], total)


def _write_json(path: Path, doc: dict) -> None:
    """Write a JSON document, indented for people who open it."""
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
