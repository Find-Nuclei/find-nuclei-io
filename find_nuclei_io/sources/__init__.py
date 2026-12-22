"""Sources: each reads one tool's results and builds `CellTable`s.

A source registers its click command in `COMMANDS`; the command line adds them all.
"""

from .spatialdata.command import spatialdata_command

COMMANDS = [spatialdata_command]
