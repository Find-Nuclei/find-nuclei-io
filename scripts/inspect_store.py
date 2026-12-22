"""Print what a SpatialData store holds, for the facts the viewer's reader depends on.

Usage:
    .venv/bin/python scripts/inspect_store.py STORE
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def root_facts(store: Path) -> dict:
    """Zarr format, consolidated metadata and the spatialdata attributes of the root."""
    v3 = store / "zarr.json"
    if v3.is_file():
        doc = json.loads(v3.read_text())
        return {
            "zarr_format": 3,
            "consolidated": "consolidated_metadata" in doc,
            "spatialdata_attrs": doc.get("attributes", {}).get("spatialdata_attrs"),
        }
    attrs = json.loads((store / ".zattrs").read_text()) if (store / ".zattrs").is_file() else {}
    return {
        "zarr_format": 2,
        "consolidated": (store / ".zmetadata").is_file(),
        "spatialdata_attrs": attrs.get("spatialdata_attrs"),
    }


def main(argv: list[str]) -> int:
    """Print the facts.

    Args:
        argv (list[str]): The store path.

    Returns:
        int: 0, or 2 without a path.
    """
    if not argv:
        print(__doc__)
        return 2
    import spatialdata
    from scipy import sparse

    store = Path(argv[0])
    print("root:", root_facts(store))
    sdata = spatialdata.read_zarr(store)
    for group in ("images", "labels", "points", "shapes", "tables"):
        print(f"{group}:", list(getattr(sdata, group).keys()))
    for name, adata in sdata.tables.items():
        print(f"\ntable {name}: {adata.n_obs} x {adata.n_vars}")
        print("  spatialdata_attrs:", adata.uns.get("spatialdata_attrs"))
        print("  obs:", {c: str(adata.obs[c].dtype) for c in adata.obs.columns})
        print("  var:", list(adata.var.columns), "first names:", list(adata.var_names[:5]))
        x = adata.X
        print(
            "  X:",
            type(x).__name__,
            getattr(x, "dtype", None),
            "nnz" if sparse.issparse(x) else "",
            getattr(x, "nnz", ""),
        )
        print("  layers:", {k: type(v).__name__ for k, v in adata.layers.items()})
        print("  raw:", adata.raw is not None, " obsm:", list(adata.obsm.keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
