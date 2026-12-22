"""The command line."""

from click.testing import CliRunner

from find_nuclei_io.cli import main

from . import stores


def run(*args):
    return CliRunner().invoke(main, list(map(str, args)))


def test_prepares_a_store(store):
    result = run("spatialdata", store)
    assert result.exit_code == 0, result.output
    cells = len(stores.label_values())
    assert f'{cells} cells and 11 genes (counts) of the mask "blobs_labels"' in result.output
    assert "Drop cells.zarr on the viewer." in result.output


def test_names_the_feature_and_its_unit(store):
    result = run("spatialdata", store, "--feature", "Protein", "--unit", "a.u.")
    assert result.exit_code == 0, result.output
    assert "and 11 features (Protein, a.u.) of the mask" in result.output


def test_second_run_needs_replace(store):
    run("spatialdata", store)
    result = run("spatialdata", store)
    assert result.exit_code == 1 and "--replace" in result.output


def test_no_stated_link(store_of):
    result = run("spatialdata", store_of("none"))
    assert result.exit_code == 2 and "does not say which cell" in result.output


def test_not_a_store(tmp_path):
    result = run("spatialdata", tmp_path / "no-such.zarr")
    assert result.exit_code == 2 and "No SpatialData store at" in result.output


def test_version():
    assert run("--version").output.startswith("find-nuclei-io, version 0.1.1")
