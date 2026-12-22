"""Write the test stores to a folder, for tests in other repositories (the viewer).

Usage:
    .venv/bin/python scripts/make_fixtures.py OUT_DIR [--prepared]

Writes OUT_DIR/<variant>.zarr for every variant in tests/stores.py. With --prepared,
the "instance" store also gets its find_nuclei/ run.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from find_nuclei_io.sources.spatialdata import convert_store  # noqa: E402
from tests import stores  # noqa: E402


def main(argv: list[str]) -> int:
    """Write the stores.

    Args:
        argv (list[str]): OUT_DIR, then optionally --prepared.

    Returns:
        int: 0 on success, 2 on a usage error.
    """
    if not argv:
        print(__doc__)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for link in stores.LINKS:
            path = stores.write(out / f"{link}.zarr", link)
            print(f"wrote {path}")
    if "--prepared" in argv[1:]:
        print(f"prepared {convert_store(out / 'instance.zarr').run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
