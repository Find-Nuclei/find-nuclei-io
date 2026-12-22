"""The `find-nuclei-io` command: one subcommand per source."""

from __future__ import annotations

import logging

import click

from . import __version__
from .sources import COMMANDS


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="find-nuclei-io")
def main() -> None:
    """Bring cell results from other tools into Find Nuclei.

    Each command reads one tool's results and writes a Find Nuclei analytics run
    beside them. The tool's own files are not changed.
    """
    # Reason: the readers underneath log internal notes ("no parent found ...") that
    # mean nothing to the user; real problems arrive as exceptions.
    for name in ("ome_zarr", "spatialdata"):
        logging.getLogger(name).setLevel(logging.ERROR)


for _command in COMMANDS:
    main.add_command(_command)
