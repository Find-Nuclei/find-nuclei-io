"""A SpatialData table as the cells of one mask."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from ...errors import TableProblemError
from ...model import CellTable
from .draw import cell_geometries, level0_size, shapes_mask, to_image_pixels
from .link import TableLink
from .matrix import expression_of

UINT32_MAX = 2**32 - 1

UMAP_KEY = "X_umap"


def image_hint(sdata) -> str | None:
    """The image the masks lie on: the first named "morphology...", else the first image.

    Args:
        sdata (SpatialData): The store.

    Returns:
        str | None: The image name, or None for a store without images.
    """
    names = list(sdata.images.keys())
    morph = [n for n in names if n.startswith("morphology")]
    return (morph or names or [None])[0]


def column_array(series: pd.Series) -> pa.Array:
    """One obs column as Arrow: categories and text as strings, numbers and booleans as they are.

    Args:
        series (pd.Series): The column.

    Returns:
        pa.Array: Its values; missing values are null.
    """
    if isinstance(series.dtype, pd.CategoricalDtype) or series.dtype == object:
        values = [None if pd.isna(v) else str(v) for v in series.astype(object)]
        return pa.array(values, type=pa.string())
    if pd.api.types.is_bool_dtype(series.dtype):
        return pa.array(series.to_numpy(), type=pa.bool_())
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pa.array(series.to_numpy(), from_pandas=True)
    return pa.array([None if pd.isna(v) else str(v) for v in series], type=pa.string())


def kept_rows(obs: pd.DataFrame, link: TableLink) -> np.ndarray:
    """Positions of the rows that belong to the linked element and name a cell.

    In a mask 0 is background, so a row with value 0 names no cell; a shapes element's
    id 0 is a cell like any other.

    Args:
        obs (pd.DataFrame): The table's obs.
        link (TableLink): The link.

    Returns:
        np.ndarray: Row positions, in table order.
    """
    values = obs[link.value_column].to_numpy()
    keep = values > 0 if link.kind == "labels" else np.ones(len(values), dtype=bool)
    if link.region_key:
        keep &= (obs[link.region_key].astype(str) == link.label).to_numpy()
    return np.flatnonzero(keep)


def cell_table(sdata, link: TableLink, *, with_genes: bool = True) -> CellTable:
    """The linked table's cells: one row per mask value, its obs columns, UMAP and genes.

    Args:
        sdata (SpatialData): The store.
        link (TableLink): Which table and mask.
        with_genes (bool): Read the gene values too.

    Returns:
        CellTable: The cells, ready for the writer.

    Raises:
        TableProblemError: A mask value appears on more than one row.
    """
    adata = sdata.tables[link.table]
    obs = adata.obs
    rows = kept_rows(obs, link)
    ids = obs[link.value_column].to_numpy()[rows].astype(np.int64)
    unique, counts = np.unique(ids, return_counts=True)
    if np.any(counts > 1):
        twice = int(unique[counts > 1][0])
        raise TableProblemError(
            f'The table "{link.table}" names cell {twice} of the mask "{link.label}" more than once.'
        )
    skip = {link.value_column, link.region_key}
    columns = {str(name): column_array(obs[name].iloc[rows]) for name in obs.columns if name not in skip}
    if UMAP_KEY in adata.obsm:
        umap = np.asarray(adata.obsm[UMAP_KEY])[rows]
        columns["umap_0"] = pa.array(umap[:, 0].astype(np.float64))
        columns["umap_1"] = pa.array(umap[:, 1].astype(np.float64))
    notes = []
    others = [t for t in sdata.tables.keys() if t != link.table]
    if others:
        notes.append(f"Left out the other tables: {', '.join(others)}.")
    expression = expression_of(adata, rows, ids) if with_genes and adata.n_vars else None
    image = image_hint(sdata)
    table = CellTable(
        label_name=link.label,
        image_hint=image,
        object_ids=ids,
        columns=columns,
        expression=expression,
        notes=notes,
    )
    if link.kind == "shapes":
        _add_mask(sdata, link, table, image)
    return table


def mask_values(ids: np.ndarray) -> np.ndarray | None:
    """The mask value of each cell: its id when every id fits 1..2^32-1, else 1, 2, 3 ... in row order.

    Args:
        ids (np.ndarray): The cells' ids.

    Returns:
        np.ndarray | None: None when the ids serve as mask values; else uint32 values.
    """
    if len(ids) == 0 or (ids.min() >= 1 and ids.max() <= UINT32_MAX):
        return None
    return np.arange(1, len(ids) + 1, dtype=np.uint32)


def _add_mask(sdata, link: TableLink, table: CellTable, image: str | None) -> None:
    """Give a shapes-linked table the mask its cells are drawn into."""
    if image is None:
        raise TableProblemError("The store has no image to draw the cells on.")
    element = link.draw or link.label
    gdf = sdata.shapes[element]
    table.label_values = mask_values(table.object_ids)
    values = table.label_values if table.label_values is not None else table.object_ids.astype(np.uint32)
    # Reason: geometries go in the table's row order, so geometry i gets row i's value.
    geoms = cell_geometries(gdf.loc[table.object_ids], to_image_pixels(sdata, element, image))
    height, width = level0_size(sdata.images[image])
    table.label_name = element
    table.mask = shapes_mask(element, geoms, values, height, width)
    if element != link.label:
        table.notes.append(f'Drew the cells from "{element}", the outlines of "{link.label}".')
