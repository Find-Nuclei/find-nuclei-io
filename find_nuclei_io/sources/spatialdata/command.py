"""`find-nuclei-io spatialdata <store>`."""

from __future__ import annotations

from pathlib import Path

import click

from ...errors import FindNucleiIoError
from .convert import ConvertSummary, convert_store


def _size(n: int) -> str:
    """A byte count for people: kB, MB or GB."""
    for unit, step in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= step:
            return f"{n / step:.1f} {unit}"
    return f"{n} bytes"


@click.command("spatialdata")
@click.argument("store", type=click.Path(path_type=Path))
@click.option(
    "--label", default=None, help="The mask whose cells to write. Default: every mask the table names."
)
@click.option(
    "--feature",
    default=None,
    help='What the table measures, such as "Protein". Default: "Gene", or what it says.',
)
@click.option("--unit", default=None, help='The unit of the values, such as "mg/kg", for the colour bar.')
@click.option(
    "--umap",
    default=None,
    type=click.Path(path_type=Path),
    help="A CSV with each cell's name and its two UMAP coordinates, as 10x writes projection.csv.",
)
@click.option("--replace", is_flag=True, help="Replace the run this store already holds.")
def spatialdata_command(
    store: Path, label: str | None, feature: str | None, unit: str | None, umap: Path | None, replace: bool
) -> None:
    """Prepare a SpatialData store for the Find Nuclei viewer.

    Writes STORE/find_nuclei/: one row per cell with the table's columns, every
    gene's values, and the single transcripts. The store's own files are not changed. Then drop STORE on the
    viewer at https://find-nuclei.github.io/.
    """
    click.echo(f"Reading {store} ...")
    bar = _Bar(
        {
            "mask": "Drawing the mask",
            "genes": "Writing gene values",
            "tables": "Writing the masks' tables",
            "points": "Writing transcripts",
        }
    )
    try:
        summary = convert_store(
            store, label=label, feature=feature, unit=unit, umap=umap, replace=replace, progress=bar
        )
    except FindNucleiIoError as err:
        raise _Exit(str(err), err.exit_code) from err
    finally:
        bar.close()
    genes = _features(summary) if summary.genes else ""
    many = len(summary.labels) > 1
    masks = f"in {len(summary.labels):,} masks" if many else f'of the mask "{summary.labels[0]}"'
    click.echo(f"Prepared {summary.counted}{genes} {masks}.")
    if summary.transcripts:
        click.echo(f"{summary.transcripts:,} transcripts can be shown one by one.")
    for note in summary.notes:
        click.echo(note)
    click.echo(
        f"The run is in {summary.run} ({_size(summary.bytes_written)}). Drop {store.name} on the viewer."
    )


def _features(summary: ConvertSummary) -> str:
    """The genes written, for people: " and 313 genes (counts)", " and 40 features (Protein, mg/kg)"."""
    kind = summary.unit or summary.values
    if summary.feature == "Gene":
        return f" and {summary.genes:,} genes ({kind})"
    return f" and {summary.genes:,} features ({summary.feature}, {kind})"


class _Bar:
    """One progress bar per stage, each made once its total is known."""

    def __init__(self, labels: dict[str, str]) -> None:
        self.labels = labels
        self.stage: str | None = None
        self.bar = None
        self.shown = 0

    def __call__(self, stage: str, done: int, total: int) -> None:
        if stage != self.stage:
            self.close()
            self.stage, self.shown = stage, 0
            self.bar = click.progressbar(
                length=total, label=self.labels.get(stage.rstrip("0123456789"), stage), show_percent=True
            )
            self.bar.__enter__()
        self.bar.update(done - self.shown)
        self.shown = done

    def close(self) -> None:
        if self.bar is not None:
            self.bar.__exit__(None, None, None)
            self.bar = None


class _Exit(click.ClickException):
    """A user-facing error with the exit code of its cause."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.exit_code = code
