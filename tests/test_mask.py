"""Cells stored only as shapes: drawn into a mask written with the run."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import spatialdata
import zarr

from find_nuclei_io.errors import TableProblemError
from find_nuclei_io.format import labels as labels_module
from find_nuclei_io.format.labels import level_shapes, write_labels
from find_nuclei_io.model import MaskSource
from find_nuclei_io.sources.spatialdata import convert_store
from find_nuclei_io.sources.spatialdata.draw import shapes_mask
from find_nuclei_io.sources.spatialdata.link import stated_link


def bundle(store):
    return store / "find_nuclei" / "cells"


def mask_level(store, name, level=0):
    return np.asarray(zarr.open_group(bundle(store) / "labels", mode="r")[name][str(level)])


def test_shapes_link_prefers_the_polygons_with_the_same_ids(written_stores):
    link = stated_link(spatialdata.read_zarr(written_stores["shapes"]))
    assert (link.kind, link.label, link.draw) == ("shapes", "blobs_circles", "blobs_polygons")


def test_masks_win_over_shapes(written_stores):
    assert stated_link(spatialdata.read_zarr(written_stores["instance"])).kind == "labels"


def test_each_polygon_carries_its_rows_value(store_of):
    store = store_of("shapes")
    summary = convert_store(store)
    assert summary.labels == ["blobs_polygons"]
    m = pq.read_table(bundle(store) / "measurements.parquet").to_pydict()
    # Reason: ids 0..4 include 0, the background, so values are 1..5 in row order.
    assert m["object_id"] == [0, 1, 2, 3, 4] and m["label_value"] == [1, 2, 3, 4, 5]
    mask = mask_level(store, "blobs_polygons")
    assert mask.shape == (512, 512)
    polygons = spatialdata.read_zarr(store).shapes["blobs_polygons"]
    for oid, value in zip(m["object_id"], m["label_value"]):
        p = polygons.geometry[oid].representative_point()
        assert mask[int(p.y), int(p.x)] == value
    assert set(np.unique(mask)) <= {0, 1, 2, 3, 4, 5}
    assert 'Drew the cells from "blobs_polygons", the outlines of "blobs_circles".' in summary.notes


def test_manifest_declares_the_mask(store_of, schemas):
    from jsonschema import Draft202012Validator

    store = store_of("shapes")
    convert_store(store)
    doc = json.loads((bundle(store) / "manifest.json").read_text())
    assert doc["target"]["labelName"] == "blobs_polygons"
    assert doc["measurements"]["labelValueColumn"] == "label_value"
    assert doc["labels"] == {
        "blobs_polygons": {
            "path": "labels",
            "rootType": "labels-group",
            "scope": "image",
            "format": "ome-ngff-0.5",
        }
    }
    assert list(Draft202012Validator(schemas[doc["$schema"]]).iter_errors(doc)) == []
    group = json.loads((bundle(store) / "labels/zarr.json").read_text())
    assert group["attributes"]["ome"] == {"version": "0.5", "labels": ["blobs_polygons"]}


def test_circles_with_ids_from_one_are_their_own_values(store_of):
    store = store_of("circles_from_1")
    convert_store(store)
    doc = json.loads((bundle(store) / "manifest.json").read_text())
    assert doc["measurements"]["labelValueColumn"] == "object_id"
    assert "label_value" not in pq.read_schema(bundle(store) / "measurements.parquet").names
    mask = mask_level(store, "blobs_circles")
    circles = spatialdata.read_zarr(store).shapes["blobs_circles"]
    discs = circles.geometry.buffer(circles["radius"])
    for oid in circles.index:
        c = circles.geometry[oid]
        # Reason: blobs circles 3 and 4 cover each other's centres; the later cell wins.
        expected = [j for j in circles.index if discs[j].contains(c)][-1]
        assert mask[int(c.y), int(c.x)] == expected


def test_pyramid_halves_and_keeps_values(store_of):
    store = store_of("shapes")
    convert_store(store)
    full, half = mask_level(store, "blobs_polygons"), mask_level(store, "blobs_polygons", 1)
    assert half.shape == (256, 256)
    assert np.array_equal(half, full[::2, ::2])


def test_level_shapes_stop_above_the_smallest_side():
    assert level_shapes(512, 512) == [(512, 512), (256, 256)]
    assert level_shapes(1025, 2000) == [(1025, 2000), (513, 1000), (257, 500)]


def test_tiles_meet_without_seams(tmp_path, monkeypatch):
    monkeypatch.setattr(labels_module, "TILE", 512)
    h, w = 1100, 700
    expected = (np.arange(h * w, dtype=np.uint32).reshape(h, w) % 9) + 1
    mask = MaskSource("m", h, w, lambda y0, y1, x0, x1: expected[y0:y1, x0:x1])
    write_labels(tmp_path / "labels", mask)
    group = zarr.open_group(tmp_path / "labels", mode="r")
    assert np.array_equal(np.asarray(group["m"]["0"]), expected)
    assert np.array_equal(np.asarray(group["m"]["1"]), expected[::2, ::2])


def test_later_cells_win_where_they_overlap():
    from shapely.geometry import box

    geoms = np.array([box(0, 0, 10, 10), box(5, 5, 15, 15)], dtype=object)
    tile = shapes_mask("m", geoms, np.array([1, 2], dtype=np.uint32), 20, 20).render(0, 20, 0, 20)
    assert tile[7, 7] == 2 and tile[2, 2] == 1 and tile[18, 18] == 0


def test_value_zero_is_refused():
    from shapely.geometry import box

    with pytest.raises(TableProblemError, match="background"):
        shapes_mask("m", np.array([box(0, 0, 1, 1)], dtype=object), np.array([0], dtype=np.uint32), 4, 4)


def test_shapes_and_image_in_two_shared_coordinate_systems():
    # Visium HD: spatialdata refuses to choose between two equal paths; either gives the same place.
    from spatialdata.transformations import Scale, set_transformation

    from find_nuclei_io.sources.spatialdata.draw import to_image_pixels

    sdata = spatialdata.datasets.blobs()
    image, shapes = sdata.images["blobs_image"], sdata.shapes["blobs_polygons"]
    for system, size in (("slide", 1.0), ("small", 0.25)):
        set_transformation(image, Scale([size, size], axes=("x", "y")), system)
        set_transformation(shapes, Scale([2 * size, 2 * size], axes=("x", "y")), system)
    for element in (image, shapes):
        spatialdata.transformations.remove_transformation(element, "global")
    assert np.allclose(to_image_pixels(sdata, "blobs_polygons", "blobs_image"), np.diag([2.0, 2.0, 1.0]))


def test_shapes_and_image_with_no_shared_coordinate_system():
    from spatialdata.transformations import Identity, set_transformation

    from find_nuclei_io.sources.spatialdata.draw import to_image_pixels

    sdata = spatialdata.datasets.blobs()
    set_transformation(sdata.shapes["blobs_polygons"], {"elsewhere": Identity()}, set_all=True)
    with pytest.raises(TableProblemError, match="no coordinate system"):
        to_image_pixels(sdata, "blobs_polygons", "blobs_image")
