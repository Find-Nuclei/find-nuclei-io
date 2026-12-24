"""A SpatialData table as the cells of one mask."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from ...errors import TableProblemError
from ...model import CellTable
from .draw import cell_geometries, level0_size, same_place, shapes_mask, to_image_pixels
from .link import TableLink, other_shapes_note, other_tables_note
from .matrix import expression_of
from .places import add_centroids, add_umap, mask_centroids

UINT32_MAX = 2**32 - 1
# Reason: a browser reads an id as a double, which holds whole numbers up to here.
SAFE_ID_MAX = 2**53 - 1

UMAP_KEY = "X_umap"


def image_hint(sdata, mask: str | None = None) -> str | None:
    """The image a mask lies on: the one placed exactly as the mask, else the first named "morphology...", else the first.

    Args:
        sdata (SpatialData): The store.
        mask (str | None): The mask, when the store has it.

    Returns:
        str | None: The image name, or None for a store without images.
    """
    names = list(sdata.images.keys())
    if mask in sdata.labels:
        names = [n for n in names if same_place(sdata, mask, n)] or names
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
    values = obs[link.value_column]
    keep = (values > 0).to_numpy(copy=True) if link.kind == "labels" else np.ones(len(values), dtype=bool)
    if link.region_key:
        keep &= (obs[link.region_key].astype(str) == link.label).to_numpy()
    return np.flatnonzero(keep)


def cell_table(
    sdata, link: TableLink, *, with_genes: bool = True, places: pd.DataFrame | None = None
) -> CellTable:
    """The linked table's cells: one row per mask value, its obs columns, places, UMAP and genes.

    Args:
        sdata (SpatialData): The store.
        link (TableLink): Which table and mask.
        with_genes (bool): Read the gene values too.
        places (pd.DataFrame | None): A UMAP from a file (`read_umap`), used instead of the table's own.

    Returns:
        CellTable: The cells, ready for the writer.

    Raises:
        TableProblemError: A mask value appears on more than one row.
    """
    adata = sdata.tables[link.table]
    obs = adata.obs
    rows = kept_rows(obs, link)
    notes = []
    names = obs[link.value_column].iloc[rows]
    if names.duplicated().any():
        twice = names[names.duplicated()].iloc[0]
        raise TableProblemError(
            f'The table "{link.table}" names cell {twice} of the mask "{link.label}" more than once.'
        )
    if link.kind == "shapes":
        drawn = names.astype(str).isin(sdata.shapes[link.draw or link.label].index.astype(str)).to_numpy()
        if not drawn.all():
            notes.append(f"Left out {link.count(int((~drawn).sum()))} without an outline in the store.")
            rows, names = rows[drawn], names[drawn]
    ids = whole_ids(names)
    skip = {link.region_key}
    if ids is None:
        ids = np.arange(1, len(rows) + 1, dtype=np.int64)
    else:
        skip.add(link.value_column)
    columns = {str(name): column_array(obs[name].iloc[rows]) for name in obs.columns if name not in skip}
    if link.value_column not in skip:
        columns[link.value_column] = pa.array(names.astype(str).tolist(), type=pa.string())
    if UMAP_KEY in adata.obsm:
        umap = np.asarray(adata.obsm[UMAP_KEY])[rows]
        columns["umap_0"] = pa.array(umap[:, 0].astype(np.float64))
        columns["umap_1"] = pa.array(umap[:, 1].astype(np.float64))
    notes += [note for note in (other_tables_note(sdata, link.table), other_shapes_note(sdata, link)) if note]
    expression = expression_of(adata, rows, ids) if with_genes and adata.n_vars else None
    image = image_hint(sdata, link.label)
    table = CellTable(
        label_name=link.label,
        image_hint=image,
        object_ids=ids,
        columns=columns,
        expression=expression,
        notes=notes,
    )
    if places is not None:
        named = [names, obs.index[rows].to_series()] + (
            [obs["cell_id"].iloc[rows]] if "cell_id" in obs else []
        )
        add_umap(table, named, places)
    if link.kind == "shapes":
        _add_mask(sdata, link, table, image, names)
    else:
        add_centroids(table, *mask_centroids(sdata.labels[link.label], ids))
    return table


def whole_ids(names: pd.Series) -> np.ndarray | None:
    """The cells' ids as int64, or None when they are text or too large for a browser to tell apart.

    MERSCOPE numbers its cells with 19 digits; the viewer reads the last ones as zeros.

    Args:
        names (pd.Series): The ids as the table stores them.

    Returns:
        np.ndarray | None: The ids; None when the cells must be numbered anew.
    """
    if not pd.api.types.is_integer_dtype(names.dtype):
        return None
    if len(names) and (int(names.max()) > SAFE_ID_MAX or int(names.min()) < -SAFE_ID_MAX):
        return None
    return names.to_numpy().astype(np.int64)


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


def _add_mask(sdata, link: TableLink, table: CellTable, image: str | None, names: pd.Series) -> None:
    """Give a shapes-linked table the mask its cells are drawn into."""
    if image is None:
        raise TableProblemError("The store has no image to draw the cells on.")
    element = link.draw or link.label
    gdf = sdata.shapes[element]
    table.label_values = mask_values(table.object_ids)
    values = table.label_values if table.label_values is not None else table.object_ids.astype(np.uint32)
    # Reason: geometries go in the table's row order, so geometry i gets row i's value.
    at = pd.Index(gdf.index.astype(str)).get_indexer(names.astype(str))
    geoms = cell_geometries(gdf.iloc[at], to_image_pixels(sdata, element, image))
    middles = shapely.centroid(geoms)
    add_centroids(table, shapely.get_x(middles), shapely.get_y(middles))
    height, width = level0_size(sdata.images[image])
    table.label_name = element
    table.mask = shapes_mask(element, geoms, values, height, width)
    if element != link.label:
        table.notes.append(f'Drew the mask from "{element}", the outlines of "{link.label}".')
