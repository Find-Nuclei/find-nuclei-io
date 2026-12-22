"""Stores shaped as spatialdata-io writes them for instruments other than Xenium, small and made up."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

FIRST_ID = 4057517800002100001
MICRONS = 0.5


def _table(region: list[str], ids, regions: list[str], key: str) -> AnnData:
    from spatialdata.models import TableModel

    counts = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2) + 1
    obs = pd.DataFrame(
        {key: ids, "part": pd.Categorical(region), "volume": np.arange(len(ids)) + 0.5},
        index=[f"c{i}" for i in range(len(ids))],
    )
    adata = AnnData(X=sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=["KRT14", "CD4"]))
    return TableModel.parse(adata, region=regions, region_key="part", instance_key=key)


def fields_of_view():
    """As CosMx: two fields of view, each with its image and mask, and one table for both.

    Returns:
        SpatialData: Images "3_image" and "16_image", masks "3_labels" (cells 1, 2) and "16_labels" (cells 1, 2, 3).
    """
    from spatialdata import SpatialData
    from spatialdata.models import Image2DModel, Labels2DModel
    from spatialdata.transformations import Identity, Translation

    images, labels = {}, {}
    for fov, cells, shift in (("16", 3, 100.0), ("3", 2, 0.0)):
        place = {fov: Identity(), "global": Translation([shift, 0.0], axes=("x", "y"))}
        mask = np.zeros((20, 30), dtype=np.uint16)
        for cell in range(1, cells + 1):
            mask[2:8, cell * 7 : cell * 7 + 5] = cell
        images[f"{fov}_image"] = Image2DModel.parse(
            np.stack([mask * 10] * 3), dims=("c", "y", "x"), transformations=dict(place)
        )
        labels[f"{fov}_labels"] = Labels2DModel.parse(mask, dims=("y", "x"), transformations=dict(place))
    region = ["3_labels"] * 2 + ["16_labels"] * 3
    table = _table(region, np.array([1, 2, 1, 2, 3], dtype=np.int64), ["16_labels", "3_labels"], "cell_ID")
    return SpatialData(images=images, labels=labels, tables={"table": table})


def outlines_in_microns(table_from: int = 0):
    """As MERSCOPE: outlines in micrometres, the cells under 19-digit ids kept as text.

    The table's last cell has no outline.

    Args:
        table_from (int): Start the table's ids this many cells later.

    Returns:
        SpatialData: Image "run_z3" of 40 x 60 pixels and outlines "run_polygons" at 2 pixels per micrometre.
    """
    import geopandas
    from shapely.geometry import MultiPolygon, box
    from spatialdata import SpatialData
    from spatialdata.models import Image2DModel, ShapesModel
    from spatialdata.transformations import Affine

    to_pixels = Affine([[1 / MICRONS, 0, 0], [0, 1 / MICRONS, 0], [0, 0, 1]], ("x", "y"), ("x", "y"))
    ids = [str(FIRST_ID + i) for i in range(12)]
    rows = [str(FIRST_ID + table_from + i) for i in range(12)]
    boxes = [MultiPolygon([box(2 * i + 1, 3, 2 * i + 2, 6)]) for i in range(11)]
    outlines = geopandas.GeoDataFrame({"geometry": boxes}, index=ids[:11])
    return SpatialData(
        images={"run_z3": Image2DModel.parse(np.zeros((1, 40, 60), dtype=np.uint16), dims=("c", "y", "x"))},
        shapes={"run_polygons": ShapesModel.parse(outlines, transformations={"global": to_pixels})},
        tables={"table": _table(["run_polygons"] * 12, rows, ["run_polygons"], "EntityID")},
    )
