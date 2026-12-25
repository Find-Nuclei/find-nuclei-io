"""Where the cells lie: on the image, and on a UMAP kept in a file beside the store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from ...errors import TableProblemError

# Reason: a mask's middle points need no more than this to say which part of an image a cell
# is in, and a level this size is read in seconds.
MASK_SIDE = 8192


def read_umap(path: Path) -> pd.DataFrame:
    """A UMAP written as CSV: the cell's name, then its two coordinates, with a header line.

    Args:
        path (Path): The file, such as 10x's analysis/umap/.../projection.csv.

    Returns:
        pd.DataFrame: The two coordinates, indexed by the cell's name as text.

    Raises:
        TableProblemError: The file is missing or holds something else.
    """
    try:
        frame = pd.read_csv(path, dtype={0: str})
        places = frame.iloc[:, 1:3].astype(np.float64)
        if places.shape[1] != 2 or places.empty:
            raise ValueError
    except (OSError, ValueError) as err:
        raise TableProblemError(
            f"{path} could not be read as a UMAP. Give a CSV with a header line, each cell's name and its two coordinates."
        ) from err
    places.index = frame.iloc[:, 0].astype(str)
    return places[~places.index.duplicated()]


def add_umap(table, names: list[pd.Series], places: pd.DataFrame) -> None:
    """Give a table the UMAP of a file, matched by the cells' names.

    Args:
        table (CellTable): The table; its columns umap_0 and umap_1 are written.
        names (list[pd.Series]): What its cells may be called, a series per naming, in row order.
        places (pd.DataFrame): From `read_umap`.

    Raises:
        TableProblemError: No cell of the file is in the table.
    """
    found = [places.index.get_indexer(n.astype(str)) for n in names]
    at = max(found, key=lambda f: int((f >= 0).sum()))
    placed = int((at >= 0).sum())
    if not placed:
        raise TableProblemError("The UMAP file names none of this table's cells.")
    for i, column in enumerate(("umap_0", "umap_1")):
        values = np.where(at >= 0, places.iloc[:, i].to_numpy()[at], np.nan)
        table.columns[column] = pa.array(values, from_pandas=True)
    table.notes.append(f"{placed:,} of {len(at):,} cells have a place on the UMAP.")


def add_centroids(table, x: np.ndarray, y: np.ndarray) -> None:
    """Write each cell's middle, in image pixels.

    A table's own centroid_x and centroid_y do not say their unit, and a viewer counts the cells
    of a region by these columns. They are kept as table_centroid_x and table_centroid_y.

    Args:
        table (CellTable): The table.
        x (np.ndarray): One value per row; NaN for a cell that is not in the mask.
        y (np.ndarray): The same, down the image.
    """
    for name, places in (("centroid_x", x), ("centroid_y", y)):
        if name in table.columns:
            table.columns[f"table_{name}"] = table.columns.pop(name)
        table.columns[name] = pa.array(np.round(places, 1), from_pandas=True)


def mask_centroids(label, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle of each cell of a mask, in the pixels of its full size.

    Args:
        label: A spatialdata labels element (DataArray, or DataTree for a pyramid).
        ids (np.ndarray): The cells' mask values.

    Returns:
        tuple[np.ndarray, np.ndarray]: x and y per id; NaN for one the mask does not hold.
    """
    levels = [label]
    if hasattr(label, "children") and label.children:
        levels = [next(iter(c.dataset.data_vars.values())) for c in label.children.values()]
    full = (int(levels[0].sizes["y"]), int(levels[0].sizes["x"]))
    level = next((lv for lv in levels if max(lv.sizes["y"], lv.sizes["x"]) <= MASK_SIDE), levels[-1])
    scale = full[0] / int(level.sizes["y"]), full[1] / int(level.sizes["x"])
    order = np.argsort(ids)
    known = ids[order]
    sums = np.zeros((3, len(ids)))
    rows = int(level.sizes["y"])
    for y0 in range(0, rows, 1024):
        block = np.asarray(level.isel(y=slice(y0, y0 + 1024)).data)
        ys, xs = np.nonzero(block)
        values = block[ys, xs].astype(np.int64)
        at = np.searchsorted(known, values)
        at[at == len(known)] = 0
        hit = known[at] == values if len(known) else np.zeros(len(values), dtype=bool)
        for i, weight in enumerate((None, xs[hit] + 0.5, ys[hit] + y0 + 0.5)):
            sums[i] += np.bincount(at[hit], weights=weight, minlength=len(ids))
    with np.errstate(invalid="ignore", divide="ignore"):
        middle = np.where(sums[0] > 0, sums[1:] / sums[0], np.nan)
    x, y = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    x[order], y[order] = middle[0] * scale[1], middle[1] * scale[0]
    return x, y
