from typing import Protocol, Self

from .box_mask import BoxMask


class Coordinate(Protocol):
    """
    One coordinate of a box or of every box of a batch.

    Python numbers, NumPy arrays with a floating dtype and ``torch.Tensor`` satisfy it without an adapter, so the
    formulas of ``BoxGeometry`` are written once for a single box and for batches of any array library.
    """

    def __add__(self, other: Self | float, /) -> Self: ...

    def __sub__(self, other: Self | float, /) -> Self: ...

    def __mul__(self, other: Self | float, /) -> Self: ...

    def __truediv__(self, other: Self | float, /) -> Self: ...

    def __gt__(self, other: Self | float, /) -> BoxMask: ...

    def __lt__(self, other: float, /) -> BoxMask: ...

    def __le__(self, other: Self | float, /) -> BoxMask: ...
