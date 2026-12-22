"""The run written inside a store."""

import hashlib
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from jsonschema import Draft202012Validator

from find_nuclei_io.errors import RunExistsError
from find_nuclei_io.sources.spatialdata import convert_store

from . import stores


def tree_hash(root: Path, exclude: str) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if rel.parts[0] == exclude or not p.is_file():
            continue
        h.update(str(rel).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def run_dir(store: Path) -> Path:
    return store / "find_nuclei"


def test_layout_and_schemas(store, schemas):
    convert_store(store)
    run = json.loads((run_dir(store) / "manifest.json").read_text())
    assert run["kind"] == "run" and run["bundles"] == [{"path": "cells", "targetLabel": "blobs_labels"}]
    bundle = json.loads((run_dir(store) / "cells/manifest.json").read_text())
    assert bundle["target"] == {"labelName": "blobs_labels", "imageHint": "blobs_image", "scope": "image"}
    assert bundle["extendedMeasurements"]["expression"] == {
        "path": "expression.parquet",
        "fk": "object_id",
        "kind": "expression",
        "descriptor": "expression.json",
    }
    for doc in (run, bundle, json.loads((run_dir(store) / "cells/expression.json").read_text())):
        errors = list(Draft202012Validator(schemas[doc["$schema"]]).iter_errors(doc))
        assert errors == []


def test_counts_come_from_the_counts_layer(store):
    convert_store(store)
    t = pq.read_table(run_dir(store) / "cells/expression.parquet")
    one = t.filter(pc.and_(pc.equal(t["gene"], 2), pc.equal(t["object_id"], 5)))
    assert one["value"].to_pylist() == [stores.count(5, 2)]
    desc = json.loads((run_dir(store) / "cells/expression.json").read_text())
    assert desc["values"] == "counts" and desc["source"] == "layers/counts"
    assert [g["column"] for g in desc["genes"]] == stores.GENES
    assert desc["genes"][-1]["featureType"] == "Negative Control Probe"


def test_genes_carry_no_unit_by_default(store):
    convert_store(store)
    desc = json.loads((run_dir(store) / "cells/expression.json").read_text())
    assert desc["feature"] == "Gene" and "unit" not in desc


def test_a_given_feature_and_unit_are_written(store, schemas):
    summary = convert_store(store, feature=" Compound ", unit="mg/kg")
    desc = json.loads((run_dir(store) / "cells/expression.json").read_text())
    assert (desc["feature"], desc["unit"]) == ("Compound", "mg/kg")
    assert (summary.feature, summary.unit) == ("Compound", "mg/kg")
    assert list(Draft202012Validator(schemas[desc["$schema"]]).iter_errors(desc)) == []


def test_a_blank_feature_or_unit_is_none(store):
    convert_store(store, feature="  ", unit="")
    desc = json.loads((run_dir(store) / "cells/expression.json").read_text())
    assert desc["feature"] == "Gene" and "unit" not in desc


def test_zero_counts_are_left_out(store):
    convert_store(store)
    t = pq.read_table(run_dir(store) / "cells/expression.parquet")
    assert 0.0 not in t["value"].to_pylist()
    # Reason: count(7, j) is 0 for every gene, so cell 7 has no row at all.
    assert 7 not in t["object_id"].to_pylist()


def test_cell_columns_and_umap(store):
    convert_store(store)
    m = pq.read_table(run_dir(store) / "cells/measurements.parquet").to_pydict()
    i = m["object_id"].index(4)
    assert m["cell_type"][i] == "A" and m["umap_0"][i] == 4 and m["umap_1"][i] == -4
    assert "region" not in m and "cell_id" not in m


def test_cell_without_a_row_is_absent_not_shifted(store):
    convert_store(store)
    m = pq.read_table(run_dir(store) / "cells/measurements.parquet").to_pydict()
    assert stores.highest_label() not in m["object_id"]
    assert sorted(m["object_id"]) == stores.label_values().tolist()


def test_store_elements_untouched(store):
    before = tree_hash(store, exclude="find_nuclei")
    convert_store(store)
    assert tree_hash(store, exclude="find_nuclei") == before


def test_refuses_an_existing_run_without_replace(store):
    convert_store(store)
    with pytest.raises(RunExistsError, match="--replace"):
        convert_store(store)


def test_replace_makes_a_new_run(store):
    convert_store(store)
    first = (run_dir(store) / "manifest.json").stat().st_mtime_ns
    convert_store(store, replace=True)
    assert (run_dir(store) / "manifest.json").stat().st_mtime_ns != first
    assert not (store / "find_nuclei.tmp").exists() and not (store / "find_nuclei.old").exists()


def test_other_tables_are_named_in_a_note(store_of):
    summary = convert_store(store_of("two_tables"))
    assert summary.notes == [
        "Left out the other tables: circles_table. To use one instead, add --replace --label blobs_circles."
    ]


def test_the_store_still_reads_with_the_run_inside(store):
    import spatialdata

    convert_store(store)
    assert set(spatialdata.read_zarr(store).tables) == {"table"}


def test_a_row_group_never_splits_a_gene(store, monkeypatch):
    from find_nuclei_io.format import writer

    monkeypatch.setattr(writer, "EXPRESSION_ROW_GROUP_VALUES", 30)
    convert_store(store)
    meta = pq.ParquetFile(run_dir(store) / "cells/expression.parquet").metadata
    assert meta.num_row_groups > 1
    ranges = []
    for i in range(meta.num_row_groups):
        stats = meta.row_group(i).column(0).statistics
        ranges.append((stats.min, stats.max))
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert hi < lo
