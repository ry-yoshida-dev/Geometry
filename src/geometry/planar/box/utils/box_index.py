from types import EllipsisType
from typing import Protocol


class IndexArray(Protocol):
    """Boolean mask or integer indices of any array library."""

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of the array.

        Returns
        -------
        tuple[int, ...]
            Size of each dimension.
        """
        ...


type BoxIndex = slice | IndexArray | tuple[int | slice | EllipsisType | IndexArray, ...]
