from types import EllipsisType
from typing import Protocol, Self

from .coordinate import Coordinate


class BoxArray(Coordinate, Protocol):
    """
    Floating-point array of boxes, of shape (..., 4), from any array library with NumPy-style operators.

    The protocol lists only what the formulas need: the shape, reading and writing one column with
    ``array[..., index]``, and elementwise arithmetic and comparison with arrays of the same kind or Python floats.
    NumPy arrays with a floating dtype (``FloatArray``), ``torch.Tensor`` and CuPy arrays satisfy it without an
    adapter, so boxes stay on the array's own device and keep its dtype.

    Immutable arrays, such as those of JAX, do not support writing a column and are not covered.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of the array.

        Returns
        -------
        tuple[int, ...]
            Size of each dimension; the last one is 4 for boxes.
        """
        ...

    def __getitem__(self, key: tuple[EllipsisType, int | slice], /) -> Self: ...

    def __setitem__(self, key: tuple[EllipsisType, int], value: Self, /) -> None: ...

    def __pow__(self, exponent: float, /) -> Self: ...
