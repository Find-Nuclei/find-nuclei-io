"""Which table row belongs to which mask value: only what the store itself states.

A wrong join colours the wrong cells and nobody sees it, so the link is never
guessed (for example by sampling the mask at a cell's centroid).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

import pandas as pd

from ...errors import NoStatedLinkError

NO_LINK = (
    "The table does not say which cell each row is: it annotates none of {labels} by a "
    "whole-number id, and it has no whole-number column named after a mask. In Python, "
    "spatialdata's set_table_annotates_spatialelement can point the table at the cells."
)
POLYGONS = {"Polygon", "MultiPolygon"}
# The share of a table's rows that must have a shape for the table to be about these shapes.
MOSTLY = 0.9


# How spatialdata-io names the bins of a Visium HD run: "square_008um", after the sample's name.
SQUARES = re.compile(r"(^|_)square_\d+um$")
# The column in which spatialdata-io numbers the spots of a Visium run.
SPOTS = "spot_id"


@dataclass(frozen=True)
class TableLink:
    """How a table's rows meet a mask's values.

    Attributes:
        table (str): The table's name in the store.
        label (str): The mask's name in the store.
        value_column (str): The obs column that holds each row's mask value.
        region_key (str | None): The obs column naming each row's element; rows of
            other elements are left out, and the column itself is not a cell column.
        kind (str): "labels" when `label` is a mask; "shapes" when it is a shapes
            element, whose cells find-nuclei-io draws into a mask.
        draw (str | None): For "shapes", the element to draw: polygons with exactly the
            same ids as `label` when the store has them, else `label` itself.
    """

    table: str
    label: str
    value_column: str
    region_key: str | None = None
    kind: Literal["labels", "shapes"] = "labels"
    draw: str | None = None

    def count(self, n: int) -> str:
        """`n` of what the mask shows, for people: "1 cell", "20,830 squares" (Visium HD's bins), "4,992 spots" (Visium)."""
        noun = "square" if SQUARES.search(self.label) else "spot" if self.value_column == SPOTS else "cell"
        return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _is_whole(series: pd.Series) -> bool:
    """True for an integer column."""
    return pd.api.types.is_integer_dtype(series.dtype)


def _names_ids(series: pd.Series) -> bool:
    """True for a column that can hold ids: whole numbers or text, never measurements."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.cat.categories.to_series()
    return _is_whole(series) or pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)


def _regions(attrs: dict) -> list[str]:
    """The elements a table annotates, as a list."""
    region = attrs.get("region")
    if region is None:
        return []
    return [region] if isinstance(region, str) else list(region)


def _polygon_twin(sdata, name: str) -> str:
    """A polygon element with exactly the ids of shapes element `name`, else `name` itself.

    Reason: spatialdata-io's Xenium reader makes the table annotate cell circles while
    the real outlines sit in cell_boundaries under the same ids. Equal ids, all of them,
    are what the store states; anything looser would be a guess.
    """
    index = sdata.shapes[name].index
    for other, gdf in sdata.shapes.items():
        if other == name or len(gdf) != len(index):
            continue
        if set(gdf.geom_type.unique()) <= POLYGONS and gdf.index.equals(index):
            return other
    return name


def stated_link(sdata, label: str | None = None) -> TableLink:
    """Find the table and column that tie rows to cells: a mask's values, or a shapes element's ids.

    Masks first. Rule 1: a table annotates the mask (`region`) and its `instance_key`
    column holds whole numbers. Rule 2: a table has a whole-number obs column named
    exactly after the mask. Then shapes. Rule 3: a table annotates a shapes element by
    an `instance_key` whose values are ids of that element, as whole numbers or as text.

    Args:
        sdata (SpatialData): The store, read by spatialdata.
        label (str | None): Only this mask or shapes element; every one when None.

    Returns:
        TableLink: The first link found.

    Raises:
        NoStatedLinkError: No table states a link.
    """
    masks = [label] if label else list(sdata.labels.keys())
    for name in masks:
        if name not in sdata.labels:
            continue
        for table_name, adata in sdata.tables.items():
            attrs = adata.uns.get("spatialdata_attrs", {}) or {}
            key = attrs.get("instance_key")
            if name in _regions(attrs) and key in adata.obs and _is_whole(adata.obs[key]):
                return TableLink(table_name, name, key, attrs.get("region_key"))
        for table_name, adata in sdata.tables.items():
            if name in adata.obs and _is_whole(adata.obs[name]):
                return TableLink(table_name, name, name)
    shapes = [label] if label else list(sdata.shapes.keys())
    for name in shapes:
        if name not in sdata.shapes:
            continue
        for table_name, adata in sdata.tables.items():
            attrs = adata.uns.get("spatialdata_attrs", {}) or {}
            key, region_key = attrs.get("instance_key"), attrs.get("region_key")
            if name not in _regions(attrs) or key not in adata.obs or not _names_ids(adata.obs[key]):
                continue
            rows = adata.obs[key]
            if region_key in adata.obs:
                rows = rows[adata.obs[region_key].astype(str) == name]
            # Reason: compared as text, as an instrument may number its cells or name them (MERSCOPE writes "4057517800002100001").
            # A few cells may lack an outline: spatialdata-io drops those that cross themselves.
            if len(rows) and rows.astype(str).isin(sdata.shapes[name].index.astype(str)).mean() >= MOSTLY:
                return TableLink(table_name, name, key, region_key, "shapes", _polygon_twin(sdata, name))
    named = sorted(set(masks + shapes)) if label is None else [label]
    shown = ", ".join(f'"{n}"' for n in named) or "(the store has no masks or shapes)"
    raise NoStatedLinkError(NO_LINK.format(labels=shown))


def other_tables_note(sdata, used: str) -> str | None:
    """What to say of the tables that were not used, and which masks would take them.

    Args:
        sdata (SpatialData): The store.
        used (str): The table that was used.

    Returns:
        str | None: The sentence; None when there is no other table.
    """
    others = [name for name in sdata.tables if name != used]
    if not others:
        return None
    note = f"Left out the other tables: {', '.join(others)}."
    regions = [
        r for name in others for r in _regions(sdata.tables[name].uns.get("spatialdata_attrs", {}) or {})
    ]
    masks = [r for r in dict.fromkeys(regions) if r in sdata.labels or r in sdata.shapes]
    if masks:
        note += f" To use one instead, add --replace --label {' or --label '.join(masks)}."
    return note


def other_shapes_note(sdata, link: TableLink) -> str | None:
    """What to say of the other shapes elements the same table annotates: one run holds one of them.

    Args:
        sdata (SpatialData): The store.
        link (TableLink): The link used.

    Returns:
        str | None: The sentence; None when there is no other, or the link is to a mask.
    """
    if link.kind != "shapes":
        return None
    regions = _regions(sdata.tables[link.table].uns.get("spatialdata_attrs", {}) or {})
    others = [name for name in regions if name != link.label and name in sdata.shapes]
    if not others:
        return None
    return f"Left out the cells of {', '.join(others)}. To use one instead, add --replace --label {' or --label '.join(others)}."


def stated_links(sdata, label: str | None = None) -> list[TableLink]:
    """The link found first, and the other masks its table annotates the same way.

    A CosMx store has one table for all its fields of view, each with a mask of its own.

    Args:
        sdata (SpatialData): The store, read by spatialdata.
        label (str | None): Only this mask or shapes element; every one when None.

    Returns:
        list[TableLink]: At least one link.

    Raises:
        NoStatedLinkError: No table states a link.
    """
    first = stated_link(sdata, label)
    regions = _regions(sdata.tables[first.table].uns.get("spatialdata_attrs", {}) or {})
    if label or first.kind != "labels" or first.region_key is None or first.label not in regions:
        return [first]
    others = [name for name in regions if name != first.label and name in sdata.labels]
    return [first, *(replace(first, label=name) for name in others)]
