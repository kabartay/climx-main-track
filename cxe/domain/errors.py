"""Errors raised deliberately by the package.

Every message names the offending file, variable, index or key so a failed run can be traced without a debugger.
"""


class CxeError(Exception):
    """Base class of every deliberate error in ``cxe``."""


class DataError(CxeError):
    """Input data is missing, malformed or inconsistent (shape, calendar, units)."""


class SubmissionError(CxeError):
    """A submission frame breaks the competition format (rows, columns, order, finiteness)."""
