"""Convert a SpatialData store: read it, find the link, write the run inside it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...errors import NotAStoreError
from ...format import write_run
from ...format.schemas import RUN_FOLDER
from ...format.writer import Progress
from .cells import cell_table
from .link import stated_links
from .places import read_umap
from .points import point_tables

READ_ELEMENTS = ("images", "labels", "shapes", "tables")


@dataclass(frozen=True)
class ConvertSummary:
    """What a conversion wrote.

    Attributes:
        run (Path): The run folder inside the store.
        labels (list[str]): The masks the cells belong to; several for a store with a mask per field of view.
        cells (int): Cells written.
        counted (str): The same for people: "612 cells", "20,830 squares".
        genes (int): Genes in the expression table (0 without one).
        values (str | None): "counts" or "X as stored"; None without genes.
        feature (str | None): What the genes are called ("Gene", "Protein"); None without genes.
        unit (str | None): The values' unit; None when it was not given.
        transcripts (int): Single transcripts written; 0 for a store without them.
        bytes_written (int): Size of the run.
        notes (list[str]): What was left out, for the user.
    """

    run: Path
    labels: list[str]
    cells: int
    counted: str
    genes: int
    values: str | None
    feature: str | None
    unit: str | None
    transcripts: int
    bytes_written: int
    notes: list[str]


def is_spatialdata_store(path: Path) -> bool:
    """True for a folder whose root attributes carry `spatialdata_attrs` (Zarr v2 or v3).

    Args:
        path (Path): The folder.

    Returns:
        bool: Whether spatialdata wrote it.
    """
    for name in ("zarr.json", ".zattrs"):
        meta = path / name
        if meta.is_file() and "spatialdata_attrs" in meta.read_text(encoding="utf-8", errors="replace"):
            return True
    return False


def read_store(store: Path):
    """Read a store with spatialdata, after checking it is one.

    Args:
        store (Path): The store folder.

    Returns:
        SpatialData: The store.

    Raises:
        NotAStoreError: The path is not a SpatialData store.
    """
    if not store.is_dir() or not is_spatialdata_store(store):
        raise NotAStoreError(
            f"No SpatialData store at {store}. Give the folder spatialdata wrote, such as sample.zarr."
        )
    import spatialdata  # Reason: slow to import; only a real conversion needs it.

    # Reason: points (transcripts, often GB) are read from their own files (points.py); skipping
    # them here makes reading faster and lets a store without its points still convert.
    return spatialdata.read_zarr(store, selection=READ_ELEMENTS)


def convert_store(
    store: Path,
    *,
    label: str | None = None,
    feature: str | None = None,
    unit: str | None = None,
    umap: Path | None = None,
    replace: bool = False,
    progress: Progress | None = None,
    sdata=None,
) -> ConvertSummary:
    """Write `<store>/find_nuclei/`: the cells of each linked mask, with their genes.

    The store's own elements are read, never written.

    Args:
        store (Path): The store folder.
        label (str | None): Only this mask; every one the first linked table annotates when None.
        feature (str | None): What the table measures, singular ("Protein"); from the
            table's feature types when None.
        unit (str | None): The values' unit, shown on the colour bar.
        umap (Path | None): A CSV of each cell's name and its two UMAP coordinates, for a
            table without a UMAP of its own.
        replace (bool): Replace an existing run.
        progress (Progress | None): Called as the mask and the gene values are written.
        sdata (SpatialData | None): The store already read (tests); read here when None.

    Returns:
        ConvertSummary: What was written.
    """
    store = Path(store)
    dest = store / RUN_FOLDER
    if dest.exists() and not replace:
        from ...errors import RunExistsError

        raise RunExistsError(
            f"{dest} already holds a run. Run the command again with --replace to make a new one."
        )
    # Reason: read before the store, so a wrong file is said at once and not after minutes.
    places = read_umap(umap) if umap else None
    data = sdata if sdata is not None else read_store(store)
    links = stated_links(data, label)
    tables = [cell_table(data, link, places=places) for link in links]
    for at, table in enumerate(tables):
        if at:
            table.bundle = f"cells_{at + 1}"
        if table.expression:
            table.expression.feature = (feature or "").strip() or table.expression.feature
            table.expression.unit = (unit or "").strip() or None
    points = point_tables(store)
    written = write_run(dest, tables, replace=replace, progress=progress, points=points)
    expr = tables[0].expression
    cells = sum(len(table.object_ids) for table in tables)
    return ConvertSummary(
        run=written.path,
        labels=[table.label_name for table in tables],
        cells=cells,
        counted=links[0].count(cells),
        genes=len(expr.genes) if expr else 0,
        values=expr.values if expr else None,
        feature=expr.feature if expr else None,
        unit=expr.unit if expr else None,
        transcripts=sum(len(p.x) for p in points),
        bytes_written=written.bytes_written,
        notes=list(dict.fromkeys(note for table in tables for note in table.notes)),
    )
