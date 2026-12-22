"""Errors that end a conversion, each with the exit code the command line returns."""


class FindNucleiIoError(Exception):
    """A problem the user can act on. Its message is shown as it is.

    Attributes:
        exit_code (int): The process exit code for this problem.
    """

    exit_code = 2


class RunExistsError(FindNucleiIoError):
    """The store already holds a run, and replacing it was not asked for."""

    exit_code = 1


class NotAStoreError(FindNucleiIoError):
    """The path is not a store this source reads."""


class NoStatedLinkError(FindNucleiIoError):
    """The store does not say which mask value each table row belongs to."""


class TableProblemError(FindNucleiIoError):
    """The table cannot be read as cells (for example, a cell named twice)."""
