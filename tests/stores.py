"""Small SpatialData stores for tests, built from spatialdata's blobs dataset.

Each cell's values are known from its mask value v: gene j has count (v * (j + 1)) % 7,
cell_type is "A" for even v and "B" for odd, and the UMAP is (v, -v). The cell with
the highest mask value has no row, as a filtered cell would.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

GENES = [f"G{j}" for j in range(10)] + ["NegControl_0"]
LINKS = ("instance", "column", "none", "two_tables", "shapes", "circles_from_1")


def count(value: int, gene: int) -> int:
    """The fixture's count of gene `gene` in the cell with mask value `value`."""
    return (value * (gene + 1)) % 7


def _table(values: np.ndarray, region: str, *, instance: np.ndarray, extra: dict | None = None) -> AnnData:
    from spatialdata.models import TableModel

    counts = np.array([[count(int(v), j) for j in range(len(GENES))] for v in values], dtype=np.float32)
    var = pd.DataFrame(
        {
            "gene_ids": [f"ID{j}" for j in range(len(GENES))],
            "feature_types": ["Gene Expression"] * 10 + ["Negative Control Probe"],
        },
        index=GENES,
    )
    obs = pd.DataFrame(
        {
            "cell_id": instance.astype(np.int64),
            "region": pd.Categorical([region] * len(values)),
            "cell_type": pd.Categorical(["A" if v % 2 == 0 else "B" for v in values]),
            "transcripts": counts.sum(axis=1),
            **(extra or {}),
        },
        index=[str(i) for i in range(len(values))],
    )
    adata = AnnData(X=sparse.csr_matrix(np.log1p(counts)), obs=obs, var=var)
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["X_umap"] = np.stack([values, -values], axis=1).astype(np.float64)
    return TableModel.parse(adata, region=region, region_key="region", instance_key="cell_id")


def build(link: str = "instance"):
    """A SpatialData object with one image, one mask, five circles and the table(s).

    Args:
        link (str): "instance": the table annotates the mask by cell_id. "column": it
            annotates the circles and has a "blobs_labels" column. "none": circles only.
            "two_tables": as "instance", plus a second table on the circles.
            "shapes": no table on the mask; the table annotates the five circles by their
            ids 0..4, and the polygons share those ids. "circles_from_1": circles only,
            ids 1..5, as Xenium numbers its cells.

    Returns:
        SpatialData: The store.
    """
    from spatialdata import SpatialData
    from spatialdata.datasets import blobs
    from spatialdata.models import ShapesModel

    base = blobs()
    values = np.unique(base.labels["blobs_labels"].values)
    values = values[values > 0][:-1].astype(np.int64)
    if link in ("instance", "two_tables"):
        tables = {"table": _table(values, "blobs_labels", instance=values)}
        if link == "two_tables":
            five = np.arange(5)
            tables["circles_table"] = _table(five + 1, "blobs_circles", instance=five)
    elif link == "column":
        tables = {
            "table": _table(
                values, "blobs_circles", instance=np.arange(len(values)), extra={"blobs_labels": values}
            )
        }
    elif link == "shapes":
        ids = np.arange(5)
        tables = {"table": _table(ids + 1, "blobs_circles", instance=ids)}
    elif link == "circles_from_1":
        circles = base.shapes["blobs_circles"].copy()
        circles.index = circles.index + 1
        ids = np.arange(1, 6)
        return SpatialData(
            images={"blobs_image": base.images["blobs_image"]},
            shapes={"blobs_circles": ShapesModel.parse(circles)},
            tables={"table": _table(ids, "blobs_circles", instance=ids)},
        )
    elif link == "none":
        tables = {"table": _table(values, "blobs_circles", instance=np.arange(len(values)))}
    else:
        raise ValueError(link)
    return SpatialData(
        images={"blobs_image": base.images["blobs_image"]},
        labels={"blobs_labels": base.labels["blobs_labels"]},
        shapes={
            "blobs_circles": base.shapes["blobs_circles"],
            "blobs_polygons": base.shapes["blobs_polygons"],
        },
        tables=tables,
    )


def write(path: Path, link: str = "instance") -> Path:
    """Write the store to `path` and return it."""
    build(link).write(path)
    return path


def label_values() -> np.ndarray:
    """The mask values that have a row (every value but 0 and the highest)."""
    from spatialdata.datasets import blobs

    values = np.unique(blobs().labels["blobs_labels"].values)
    return values[values > 0][:-1].astype(np.int64)


def highest_label() -> int:
    """The mask value whose cell has no row."""
    from spatialdata.datasets import blobs

    return int(np.unique(blobs().labels["blobs_labels"].values).max())
