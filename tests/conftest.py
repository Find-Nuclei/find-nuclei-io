"""Fixtures: stores written once per session, copied for tests that write into them."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import pytest

from . import stores

HERE = Path(__file__).parent
REPO = HERE.parent


@pytest.fixture(scope="session")
def written_stores(tmp_path_factory) -> dict[str, Path]:
    """Every fixture variant, written once."""
    root = tmp_path_factory.mktemp("stores")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {link: stores.write(root / f"{link}.zarr", link) for link in stores.LINKS}


@pytest.fixture
def store(written_stores, tmp_path) -> Path:
    """A fresh copy of the "instance" store, free to write into."""
    return Path(shutil.copytree(written_stores["instance"], tmp_path / "cells.zarr"))


@pytest.fixture
def store_of(written_stores, tmp_path):
    """A fresh copy of any variant."""

    def copy(link: str) -> Path:
        return Path(shutil.copytree(written_stores[link], tmp_path / f"{link}.zarr"))

    return copy


@pytest.fixture(scope="session")
def schemas() -> dict[str, dict]:
    """The published schemas by $id: run and bundle (copied), expression and points (this repo's)."""
    files = [
        HERE / "schemas/analytics-run-v1.json",
        HERE / "schemas/analytics-bundle-v1.json",
        REPO / "schemas/expression-v1.json",
        REPO / "schemas/points-v1.json",
    ]
    docs = [json.loads(f.read_text()) for f in files]
    return {d["$id"]: d for d in docs}
