from typing import Protocol

from .box_index import BoxIndex


class Selectable[ArrayT](Protocol):
    """
    Array whose leading axes can be indexed by masks and index arrays.

    ``BoxArray`` leaves this out because NumPy and torch annotate the accepted index arrays differently.
    """

    def __getitem__(self, index: BoxIndex, /) -> ArrayT: ...
