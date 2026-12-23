"""Single transcripts: read from a store, placed on its images and written as tiles."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from jsonschema import Draft202012Validator

from find_nuclei_io.format.points import write_points
from find_nuclei_io.model import PointTable
from find_nuclei_io.sources.spatialdata import convert_store
from find_nuclei_io.sources.spatialdata.points import point_tables


def space(kind: str, system: str, axes: str = "xyz", **values) -> dict:
    """One transformation to a named coordinate system."""
    listed = [{"name": a, "type": "space"} for a in axes]
    return {
        "type": kind,
        **values,
        "input": {"name": axes, "axes": listed},
        "output": {"name": system, "axes": listed},
    }


def put(store: Path, kind: str, name: str, attributes: dict) -> Path:
    """Write an element's attributes, as Zarr v3."""
    folder = store / kind / name
    folder.mkdir(parents=True)
    doc = {"zarr_format": 3, "node_type": "group", "attributes": attributes}
    (folder / "zarr.json").write_text(json.dumps(doc))
    return folder


def put_points(
    store: Path, name: str, transforms: list[dict], columns: dict, key: str | None = "feature_name"
) -> None:
    """Write a points element, in two files as dask does."""
    attrs = {
        "coordinateTransformations": transforms,
        "spatialdata_attrs": {"feature_key": key} if key else {},
    }
    folder = put(store, "points", name, attrs) / "points.parquet"
    folder.mkdir()
    table = pa.table(columns)
    half = table.num_rows // 2
    pq.write_table(table.slice(0, half), folder / "part.0.parquet")
    pq.write_table(table.slice(half), folder / "part.1.parquet")


def image(transforms: list[dict]) -> dict:
    return {"ome": {"multiscales": [{"coordinateTransformations": transforms}]}}


def test_genes_only_in_the_images_pixels(tmp_path):
    put(tmp_path, "images", "morphology", image([space("identity", "global", "cyx")]))
    put_points(
        tmp_path,
        "transcripts",
        [space("scale", "global", scale=[4.0, 4.0, 1.0])],
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "z": [0.0] * 6,
            "feature_name": pa.array(
                ["KRT14", "ERBB2", "NegControlProbe_1", "KRT14", None, "ERBB2"]
            ).dictionary_encode(),
            "qv": [40.0, 40.0, 40.0, 19.9, 40.0, 20.0],
        },
    )
    [table] = point_tables(tmp_path)
    assert table.genes == ["ERBB2", "KRT14"]
    assert [table.genes[g] for g in table.gene] == ["KRT14", "ERBB2", "ERBB2"]
    assert table.x.tolist() == [4.0, 8.0, 24.0] and table.y.tolist() == [40.0, 80.0, 240.0]
    assert table.size == pytest.approx(3.2) and table.min_quality == 20
    assert table.images == ["morphology"] and table.source == "points/transcripts"


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_each_field_of_view_gets_its_own_transcripts(tmp_path, scale):
    for n, left in (("1", 0.0), ("2", 500.0)):
        # Reason: every field also lies in one system for the whole slide, as in a CosMx store.
        slide = [[1.0, 0.0, left], [0.0, 1.0, 0.0]]
        wide = [[scale, 0.0, left], [0.0, scale, 0.0]]
        placed = [space("identity", n, "xy"), space("affine", "global", "xy", affine=slide)]
        put(tmp_path, "images", f"{n}_image", image(placed))
        mine = [
            space("affine", "global", "xy", affine=wide),
            space("scale", n, "xy", scale=[scale, scale]),
        ]
        columns = {"x": [1.0, 2.0], "y": [3.0, 4.0], "target": ["A", "B"]}
        put_points(tmp_path, f"{n}_points", mine, columns, "target")
    tables = point_tables(tmp_path)
    assert [(t.source, t.images) for t in tables] == [
        ("points/1_points", ["1_image"]),
        ("points/2_points", ["2_image"]),
    ]
    assert tables[1].x.tolist() == [scale, 2 * scale] and tables[1].min_quality is None
    assert tables[1].size == pytest.approx(4.0 if scale == 1 else 3.2)


def test_nothing_to_show(tmp_path):
    put(tmp_path, "images", "a", image([space("identity", "global", "cyx")]))
    assert point_tables(tmp_path) == []
    put_points(
        tmp_path,
        "elsewhere",
        [space("identity", "other")],
        {"x": [1.0, 2.0], "y": [1.0, 2.0], "gene": ["A", "B"]},
    )
    put_points(tmp_path, "landmarks", [space("identity", "global")], {"x": [1.0, 2.0], "y": [1.0, 2.0]}, None)
    assert point_tables(tmp_path) == []


def test_levels_tiles_and_schema(tmp_path, schemas, monkeypatch):
    monkeypatch.setattr("find_nuclei_io.format.points.PER_TILE", 500)
    monkeypatch.setattr("find_nuclei_io.format.points.SMALL", 700)
    rng = np.random.default_rng(1)
    n = 5000
    x, y = (rng.uniform(100, high, n).astype(np.float32) for high in (4100, 2100))
    gene = rng.integers(0, 3, n).astype(np.int32)
    table = PointTable(
        x=x, y=y, gene=gene, genes=["A", "B", "C"], size=3.0, min_quality=20, source="points/t"
    )
    doc = write_points(tmp_path / "1", table)
    assert list(Draft202012Validator(schemas[doc["$schema"]]).iter_errors(doc)) == []
    assert doc == json.loads((tmp_path / "1/points.json").read_text())
    assert [level["every"] for level in doc["levels"]] == [1, 4, 16]
    file = pq.ParquetFile(tmp_path / "1/points.parquet")
    group = 0
    for level in doc["levels"]:
        seen = []
        for column, row, start, count in level["tiles"]:
            part = file.read_row_group(group).to_pydict()
            assert len(part["x"]) == count and start == sum(
                file.metadata.row_group(i).num_rows for i in range(group)
            )
            left, top = level["origin"][0] + column * level["side"], level["origin"][1] + row * level["side"]
            assert min(part["x"]) >= left - 0.01 and max(part["x"]) <= left + level["side"] + 0.01
            assert min(part["y"]) >= top - 0.01 and max(part["y"]) <= top + level["side"] + 0.01
            seen += zip(part["x"], part["y"], part["gene"])
            group += 1
        every = level["every"]
        assert sorted(seen) == sorted(zip(x[::every].tolist(), y[::every].tolist(), gene[::every].tolist()))


def test_a_line_of_points_makes_few_tiles(tmp_path):
    line = np.linspace(0, 1e6, 200_000, dtype=np.float32)
    zero = np.zeros(200_000, np.int32)
    doc = write_points(
        tmp_path / "1", PointTable(x=line, y=np.ones(200_000, np.float32), gene=zero, genes=["A"], size=1.0)
    )
    assert all(len(level["tiles"]) <= 1001 for level in doc["levels"])


def test_the_run_lists_its_transcripts(store, schemas):
    put_points(
        store,
        "transcripts",
        [space("identity", "global")],
        {"x": [1.0, 2.0], "y": [3.0, 4.0], "gene": ["A", "B"]},
        "gene",
    )
    summary = convert_store(store)
    assert summary.transcripts == 2
    run = json.loads((store / "find_nuclei/manifest.json").read_text())
    assert run["points"] == [{"path": "points/1", "images": ["blobs_image"], "count": 2}]
    assert list(Draft202012Validator(schemas[run["$schema"]]).iter_errors(run)) == []
