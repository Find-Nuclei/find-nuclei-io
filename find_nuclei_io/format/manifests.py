"""The JSON documents of a run: the run manifest, bundle manifests, the expression descriptor."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .. import __version__
from ..model import CellTable
from .schemas import (
    BUNDLE_SCHEMA,
    EXPRESSION_DESCRIPTOR,
    EXPRESSION_FILE,
    EXPRESSION_SCHEMA,
    LABEL_VALUE_COLUMN,
    LABELS_FOLDER,
    MEASUREMENTS_FILE,
    RUN_SCHEMA,
)


def producer() -> dict[str, str]:
    """Who wrote the files, and when.

    Returns:
        dict[str, str]: The schemas' `producer` object.
    """
    return {
        "tool": "find-nuclei-io",
        "version": __version__,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_manifest(
    tables: list[CellTable], made_by: dict[str, str], points: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """The run manifest that lists one bundle per cell table.

    Args:
        tables (list[CellTable]): The tables, one bundle each.
        made_by (dict[str, str]): The producer object.
        points (list[dict[str, Any]] | None): The folders of transcripts, each with the images it lies on.

    Returns:
        dict[str, Any]: The manifest, ready for JSON.
    """
    return {
        "$schema": RUN_SCHEMA,
        "version": 1,
        "kind": "run",
        "bundles": [{"path": t.bundle, "targetLabel": t.label_name} for t in tables],
        **({"points": points} if points else {}),
        "producer": made_by,
    }


def bundle_manifest(table: CellTable, made_by: dict[str, str]) -> dict[str, Any]:
    """The manifest of one bundle: its measurements and, when present, its expression table.

    Args:
        table (CellTable): The cells.
        made_by (dict[str, str]): The producer object.

    Returns:
        dict[str, Any]: The manifest, ready for JSON.
    """
    target: dict[str, Any] = {"labelName": table.label_name, "scope": "image"}
    if table.image_hint:
        target["imageHint"] = table.image_hint
    manifest: dict[str, Any] = {
        "$schema": BUNDLE_SCHEMA,
        "version": 1,
        "format": "parquet",
        "target": target,
        "measurements": {
            "path": MEASUREMENTS_FILE,
            "rowCount": int(len(table.object_ids)),
            "objectIdColumn": "object_id",
            "labelValueColumn": "object_id" if table.label_values is None else LABEL_VALUE_COLUMN,
        },
        "producer": made_by,
    }
    if table.mask is not None:
        manifest["labels"] = {
            table.mask.name: {
                "path": LABELS_FOLDER,
                "rootType": "labels-group",
                "scope": "image",
                "format": "ome-ngff-0.5",
            }
        }
    if table.expression is not None:
        manifest["extendedMeasurements"] = {
            "expression": {
                "path": EXPRESSION_FILE,
                "fk": "object_id",
                "kind": "expression",
                "descriptor": EXPRESSION_DESCRIPTOR,
            }
        }
    return manifest


def expression_descriptor(table: CellTable) -> dict[str, Any]:
    """The descriptor of an expression table: its genes, in index order, and its values.

    Args:
        table (CellTable): A table whose `expression` is set.

    Returns:
        dict[str, Any]: The descriptor, ready for JSON.
    """
    expr = table.expression
    assert expr is not None
    return {
        "$schema": EXPRESSION_SCHEMA,
        "version": 1,
        "kind": "expression",
        "layout": "gene-major",
        "values": expr.values,
        "source": expr.source,
        "nonzero": expr.nonzero,
        "feature": expr.feature,
        **({"unit": expr.unit} if expr.unit else {}),
        "genes": [
            {"column": g.column, "id": g.id, "name": g.name, "featureType": g.feature_type}
            for g in expr.genes
        ],
    }
