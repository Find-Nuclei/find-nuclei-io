"""The single transcripts of a SpatialData store, placed on its images."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ...model import PointTable

# Column names a store may use when it does not name its gene column.
GENE_COLUMNS = ("feature_name", "gene", "target", "genes")
QUALITY_COLUMN = "qv"
# The least quality 10x counts a transcript with.
MIN_QUALITY = 20
# A point's width: in micrometres when the points are in them, else in pixels.
POINT_UM, POINT_PX = 0.8, 4.0
NO_GENE = re.compile(
    r"^(neg(ative)?[ _-]?(control|prb|probe)|negcontrol|unassigned|deprecated|blank|antisense|intergenic"
    r"|falsecode|systemcontrol|custom_neg)",
    re.IGNORECASE,
)


def point_tables(store: Path) -> list[PointTable]:
    """The transcripts of a store, one table for each image they lie on.

    Reason: read from the files, not with spatialdata: its table of transcripts is lazy and has text for genes,
    and only two numbers and a gene are wanted of each.

    Args:
        store (Path): The store folder.

    Returns:
        list[PointTable]: None for a store without transcripts, or without images to lay them on.
    """
    images = {p.name: _places(_attrs(p)) for p in _children(store / "images")}
    out = []
    for element in _children(store / "points"):
        attrs = _attrs(element)
        # Reason: a picture and its colour scan lie on the same points through different matrices.
        groups: dict[bytes, tuple[np.ndarray, list[str]]] = {}
        for image, matrix in _onto(_places(attrs), images).items():
            groups.setdefault(np.round(matrix, 6).tobytes(), (matrix, []))[1].append(image)
        for matrix, names in groups.values():
            table = _read(element / "points.parquet", attrs, matrix)
            if table is not None:
                table.source, table.images = f"points/{element.name}", names
                out.append(table)
    return out


def _children(folder: Path) -> list[Path]:
    """The elements of a group, by name."""
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


def _attrs(element: Path) -> dict:
    """An element's attributes, Zarr v2 or v3."""
    v3 = element / "zarr.json"
    if v3.is_file():
        return json.loads(v3.read_text(encoding="utf-8")).get("attributes", {})
    v2 = element / ".zattrs"
    return json.loads(v2.read_text(encoding="utf-8")) if v2.is_file() else {}


def _places(attrs: dict) -> dict[str, np.ndarray]:
    """Where an element lies in each coordinate system: a 3 x 3 matrix on (x, y, 1), by the system's name."""
    scales = (attrs.get("ome") or attrs).get("multiscales") or [{}]
    listed = scales[0].get("coordinateTransformations") or attrs.get("coordinateTransformations") or []
    out = {}
    for t in listed:
        axes = [a["name"] for a in t.get("input", {}).get("axes", [])]
        to = [a["name"] for a in t.get("output", {}).get("axes", [])]
        matrix = _matrix(t, axes, to)
        if matrix is not None:
            out[t["output"].get("name")] = matrix
    return out


def _matrix(t: dict, axes: list[str], to: list[str]) -> np.ndarray | None:
    """One transformation on (x, y, 1); None for a kind that is not a plain affine one."""
    if not {"x", "y"} <= set(axes):
        return None
    m = np.eye(3)
    x, y = axes.index("x"), axes.index("y")
    if t.get("type") == "scale":
        m[0, 0], m[1, 1] = t["scale"][x], t["scale"][y]
    elif t.get("type") == "translation":
        m[0, 2], m[1, 2] = t["translation"][x], t["translation"][y]
    elif t.get("type") == "affine" and {"x", "y"} <= set(to):
        for row, name in enumerate(("x", "y")):
            line = t["affine"][to.index(name)]
            m[row] = [line[x], line[y], line[len(axes)]]
    elif t.get("type") != "identity":
        return None
    return m


def _onto(points: dict[str, np.ndarray], images: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The images some points lie on, each with the matrix from the points to its pixels.

    Reason: a CosMx store has transcripts for each field of view, and all its images share one more system, the whole
    slide. The system the fewest images share says whose the points are.

    Args:
        points (dict[str, np.ndarray]): The points' places, by coordinate system.
        images (dict[str, dict[str, np.ndarray]]): The same for every image.

    Returns:
        dict[str, np.ndarray]: The matrices, by image name.
    """
    shared = {system: [n for n, at in images.items() if system in at] for system in points}
    fewest = min((len(names) for names in shared.values() if names), default=0)
    out: dict[str, np.ndarray] = {}
    for system, names in shared.items():
        if len(names) != fewest:
            continue
        for name in names:
            place = images[name][system]
            if name not in out and abs(np.linalg.det(place)) > 1e-12:
                same = np.allclose(place, points[system], atol=1e-6)
                out[name] = np.eye(3) if same else np.linalg.inv(place) @ points[system]
    return out


def _read(path: Path, attrs: dict, matrix: np.ndarray) -> PointTable | None:
    """Read the places and genes of the transcripts, controls and low quality left out."""
    if not path.exists():
        return None
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        return None
    columns = pq.ParquetFile(files[0]).schema_arrow.names
    stated = (attrs.get("spatialdata_attrs") or {}).get("feature_key")
    gene = next((c for c in (stated, *GENE_COLUMNS) if c in columns), None)
    if gene is None or not {"x", "y"} <= set(columns):
        return None
    quality = QUALITY_COLUMN if QUALITY_COLUMN in columns else None
    wanted = ["x", "y", gene, *([quality] if quality else [])]
    index: dict[str, int] = {}
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=2_000_000, columns=wanted):
            named = batch.column(gene)
            if not pa.types.is_dictionary(named.type):
                named = pc.dictionary_encode(named)
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in named.dictionary.to_pylist()]
            known = np.array(
                [index.setdefault(n, len(index)) if not NO_GENE.match(n) else -1 for n in names], np.int32
            )
            code = pc.fill_null(named.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64)
            ids = np.where(code >= 0, np.append(known, -1)[code], -1).astype(np.int32)
            x, y = (batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in ("x", "y"))
            keep = (ids >= 0) & np.isfinite(x) & np.isfinite(y)
            if quality:
                keep &= batch.column(quality).to_numpy(zero_copy_only=False) >= MIN_QUALITY
            x, y, ids = x[keep], y[keep], ids[keep]
            at = [(m[0] * x + m[1] * y + m[2]).astype(np.float32) for m in matrix[:2]]
            parts.append((at[0], at[1], ids))
    if not parts or not sum(len(p[2]) for p in parts):
        return None
    x, y, ids = (np.concatenate(column) for column in zip(*parts))
    order = sorted(index, key=str.casefold)
    rank = np.empty(len(index), np.int32)
    rank[[index[name] for name in order]] = np.arange(len(order), dtype=np.int32)
    # Reason: points in micrometres are scaled up onto the pixels; points already in pixels are not.
    scale = float(abs(np.linalg.det(matrix[:2, :2])) ** 0.5)
    size = POINT_UM * scale if scale > 1.01 else POINT_PX
    return PointTable(
        x=x, y=y, gene=rank[ids], genes=order, size=size, min_quality=MIN_QUALITY if quality else None
    )
