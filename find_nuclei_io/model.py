"""The data a source hands to the writer, independent of where it came from.

A source (SpatialData today, CellProfiler later) reads its own files and builds a
`CellTable`. The `format` package writes any `CellTable` as a Find Nuclei
analytics run, so a new source never touches the writer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pyarrow as pa

ValuesKind = Literal["counts", "X as stored"]


@dataclass(frozen=True)
class GeneInfo:
    """One gene (or control probe) of an expression table.

    Attributes:
        column (str): Unique display name: the name, else "name (id)", else the id.
        id (str): The gene's id as the source stores it (for example an Ensembl id).
        name (str): The gene's name as the source stores it.
        feature_type (str): "Gene Expression", "Negative Control Probe" and so on.
    """

    column: str
    id: str
    name: str
    feature_type: str


@dataclass
class Expression:
    """Gene values per cell, handed over one gene at a time.

    Attributes:
        genes (list[GeneInfo]): The genes, in the order their index refers to.
        values (ValuesKind): "counts" for raw counts, else "X as stored".
        source (str): Where the values came from ("layers/counts", "raw/X" or "X").
        batches (Callable[[], Iterator[pa.RecordBatch]]): Non-zero values, one batch
            per gene, with columns gene (int32), object_id (int64), value (float32),
            sorted by gene, then object_id.
        nonzero (int): How many values the batches hold in all.
        feature (str): What one of `genes` is, singular, as the viewer names it:
            "Gene", "Protein", "Compound", "Element".
        unit (str | None): The values' unit as printed ("mg/kg"); None for counts
            and for values without one.
    """

    genes: list[GeneInfo]
    values: ValuesKind
    source: str
    batches: Callable[[], Iterator[pa.RecordBatch]]
    nonzero: int
    feature: str = "Gene"
    unit: str | None = None


@dataclass
class MaskSource:
    """A cell mask the writer stores as an OME-Zarr label image, drawn one tile at a time.

    Attributes:
        name (str): The mask's name, as the viewer lists it.
        height (int): Level-0 height in pixels, equal to the image it lies on.
        width (int): Level-0 width in pixels.
        render (Callable[[int, int, int, int], np.ndarray]): Given (y0, y1, x0, x1), the
            uint32 mask of that tile; 0 is background.
    """

    name: str
    height: int
    width: int
    render: Callable[[int, int, int, int], np.ndarray]


@dataclass
class CellTable:
    """The cells of one mask, with their columns and, optionally, their genes.

    Attributes:
        label_name (str): The mask the cells belong to, by its name in the image.
        image_hint (str | None): The image the mask lies on.
        object_ids (np.ndarray): int64 mask value of each row.
        columns (dict[str, pa.Array]): Cell columns, one value per row.
        expression (Expression | None): Gene values, when the source has them.
        mask (MaskSource | None): A mask to write with the run, for cells the source
            stores only as shapes; None when the mask is already in the image.
        label_values (np.ndarray | None): uint32 mask value of each row, when it differs
            from the object id (an id of 0, or one that does not fit uint32).
        bundle (str): Folder name of the bundle inside the run.
        notes (list[str]): Sentences for the user about what was left out.
    """

    label_name: str
    image_hint: str | None
    object_ids: np.ndarray
    columns: dict[str, pa.Array]
    expression: Expression | None = None
    mask: MaskSource | None = None
    label_values: np.ndarray | None = None
    bundle: str = "cells"
    notes: list[str] = field(default_factory=list)


@dataclass
class PointTable:
    """Single transcripts on an image.

    Attributes:
        x (np.ndarray): Places along X, in the image's pixels (float32).
        y (np.ndarray): Places along Y.
        gene (np.ndarray): Each transcript's gene, as an index into `genes` (int32).
        genes (list[str]): The genes, in the order shown.
        size (float): A point's width in the image's pixels.
        min_quality (int | None): The least quality kept; None when the store gives no quality.
        source (str): The element they came from ("points/transcripts").
        images (list[str]): The images they lie on.
    """

    x: np.ndarray
    y: np.ndarray
    gene: np.ndarray
    genes: list[str]
    size: float
    min_quality: int | None = None
    source: str = ""
    images: list[str] = field(default_factory=list)
