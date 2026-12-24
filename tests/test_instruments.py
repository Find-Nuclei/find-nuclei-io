"""Stores of other instruments: a mask per field of view, and outlines under ids a browser cannot hold."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr
from click.testing import CliRunner

from find_nuclei_io.cli import main
from find_nuclei_io.errors import NoStatedLinkError
from find_nuclei_io.sources.spatialdata import convert_store
from find_nuclei_io.sources.spatialdata.link import (
    TableLink,
    other_shapes_note,
    other_tables_note,
    stated_link,
)

from .instruments import FIRST_ID, fields_of_view, outlines_in_microns


def read(path):
    return pq.read_table(path).to_pydict()


@pytest.fixture
def cosmx(tmp_path):
    store = tmp_path / "cosmx.zarr"
    fields_of_view().write(store)
    return store


@pytest.fixture
def merscope(tmp_path):
    store = tmp_path / "merscope.zarr"
    outlines_in_microns().write(store)
    return store


def test_every_field_of_view_gets_its_cells(cosmx):
    summary = convert_store(cosmx)
    assert sorted(summary.labels) == ["16_labels", "3_labels"]
    assert summary.cells == 5
    run = json.loads((cosmx / "find_nuclei/manifest.json").read_text())
    volumes = {}
    for bundle in run["bundles"]:
        folder = cosmx / "find_nuclei" / bundle["path"]
        table = read(folder / "measurements.parquet")
        volumes[bundle["targetLabel"]] = dict(zip(table["object_id"], table["volume"]))
        hint = json.loads((folder / "manifest.json").read_text())["target"]["imageHint"]
        assert hint == bundle["targetLabel"].replace("labels", "image")
    assert volumes == {"3_labels": {1: 0.5, 2: 1.5}, "16_labels": {1: 2.5, 2: 3.5, 3: 4.5}}


def test_genes_stay_with_their_field(cosmx):
    convert_store(cosmx)
    run = json.loads((cosmx / "find_nuclei/manifest.json").read_text())
    folder = next(b["path"] for b in run["bundles"] if b["targetLabel"] == "16_labels")
    rows = read(cosmx / "find_nuclei" / folder / "expression.parquet")
    krt14 = [(o, v) for g, o, v in zip(rows["gene"], rows["object_id"], rows["value"]) if g == 0]
    assert krt14 == [(1, 5.0), (2, 7.0), (3, 9.0)]


def test_one_mask_when_asked(cosmx):
    assert convert_store(cosmx, label="3_labels").labels == ["3_labels"]


def test_the_command_counts_the_masks(cosmx):
    out = CliRunner().invoke(main, ["spatialdata", str(cosmx)])
    assert out.exit_code == 0, out.output
    assert "Prepared 5 cells and 2 genes (counts) in 2 masks." in out.output


def test_long_ids_become_numbers_of_the_mask_and_stay_as_text(merscope):
    summary = convert_store(merscope)
    folder = merscope / "find_nuclei/cells"
    table = read(folder / "measurements.parquet")
    assert table["object_id"] == list(range(1, 12))
    assert table["EntityID"] == [str(FIRST_ID + i) for i in range(11)]
    assert table["volume"][2] == 2.5
    mask = zarr.open_array(str(folder / "labels/run_polygons/0"), mode="r")[:]
    assert mask.shape == (40, 60)
    # The third cell spans 5..6 by 3..6 micrometres, so columns 10 and 11 and rows 6 to 11.
    assert {tuple(p) for p in np.argwhere(mask == 3)} == {(y, x) for y in range(6, 12) for x in (10, 11)}
    assert "Left out 1 cell without an outline in the store." in summary.notes


def test_a_table_about_other_cells_is_refused(tmp_path):
    outlines_in_microns(table_from=6).write(tmp_path / "s.zarr")
    with pytest.raises(NoStatedLinkError):
        convert_store(tmp_path / "s.zarr")


def test_bins_of_visium_hd_are_called_squares():
    assert TableLink("t", "brain_square_008um", "location_id").count(20830) == "20,830 squares"
    assert TableLink("t", "square_016um", "location_id").count(1) == "1 square"
    assert TableLink("t", "my_square_cells", "cell_id").count(2) == "2 cells"


def test_the_circles_of_visium_are_called_spots():
    assert TableLink("t", "breast", "spot_id").count(4992) == "4,992 spots"
    assert TableLink("t", "breast", "spot_id").count(1) == "1 spot"


def test_a_table_of_two_samples_says_which_one_is_left_out(merscope):
    from spatialdata import read_zarr

    data = read_zarr(merscope)
    link = stated_link(data)
    assert other_shapes_note(data, link) is None
    data.shapes["second"] = data.shapes[link.label]
    data.tables[link.table].uns["spatialdata_attrs"]["region"] = [link.label, "second"]
    note = "Left out the cells of second. To use one instead, add --replace --label second."
    assert other_shapes_note(data, link) == note


def test_the_note_on_other_tables_says_how_to_use_one(merscope):
    from spatialdata import read_zarr

    data = read_zarr(merscope)
    data.tables["second"] = data.tables["table"].copy()
    assert other_tables_note(data, "table") == (
        "Left out the other tables: second. To use one instead, add --replace --label run_polygons."
    )
    assert other_tables_note(read_zarr(merscope), "table") is None
