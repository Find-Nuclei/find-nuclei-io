"""Where the cells lie: middles in image pixels, and a UMAP from a file."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr

from find_nuclei_io.errors import TableProblemError
from find_nuclei_io.model import CellTable
from find_nuclei_io.sources.spatialdata.places import add_centroids, add_umap, mask_centroids, read_umap


def _table(n):
    return CellTable("cells", None, np.arange(1, n + 1), {})


def test_middles_of_a_mask_in_its_full_pixels():
    data = np.zeros((40, 60), dtype=np.uint32)
    data[10:20, 30:40] = 7
    data[0:2, 0:2] = 9
    x, y = mask_centroids(xr.DataArray(data, dims=("y", "x")), np.array([9, 7, 5]))
    assert (x[0], y[0], x[1], y[1]) == (1, 1, 35, 15)
    assert np.isnan(x[2]) and np.isnan(y[2])


def test_middles_replace_a_tables_own_which_are_kept():
    table = _table(2)
    table.columns["centroid_x"] = pa.array([0.5, 0.7])
    add_centroids(table, np.array([10.04, np.nan]), np.array([20.0, np.nan]))
    assert table.columns["centroid_x"].to_pylist() == [10.0, None]
    assert table.columns["centroid_y"].to_pylist() == [20.0, None]
    assert table.columns["table_centroid_x"].to_pylist() == [0.5, 0.7]
    assert "table_centroid_y" not in table.columns


def test_umap_matched_by_the_name_that_fits(tmp_path):
    path = tmp_path / "projection.csv"
    path.write_text("Barcode,UMAP-1,UMAP-2\naaa-1,1.5,2\nccc-1,-3,4\n")
    table = _table(3)
    add_umap(table, [pd.Series([1, 2, 3]), pd.Series(["aaa-1", "bbb-1", "ccc-1"])], read_umap(path))
    assert table.columns["umap_0"].to_pylist() == [1.5, None, -3.0]
    assert table.columns["umap_1"] == pa.array([2.0, None, 4.0])
    assert table.notes == ["2 of 3 cells have a place on the UMAP."]


def test_a_file_that_is_no_umap_or_of_other_cells(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,x\n")
    with pytest.raises(TableProblemError, match="could not be read as a UMAP"):
        read_umap(path)
    with pytest.raises(TableProblemError, match="could not be read"):
        read_umap(tmp_path / "none.csv")
    path.write_text("Barcode,UMAP-1,UMAP-2\nzzz,1,2\n")
    with pytest.raises(TableProblemError, match="none of this table's cells"):
        add_umap(_table(1), [pd.Series(["aaa"])], read_umap(path))
