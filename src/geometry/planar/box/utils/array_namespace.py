from __future__ import annotations

import sys
from collections.abc import Sequence
from types import ModuleType
from typing import Protocol, cast

from .box_array import BoxArray


class ArrayNamespace[ArrayT: BoxArray](Protocol):
    """Functions that NumPy, torch and CuPy all offer under the same name in their top-level module."""

    def concatenate(self, arrays: Sequence[ArrayT], /) -> ArrayT:
        """
        Join arrays along the first axis.

        Parameters
        ----------
        arrays : Sequence[ArrayT]
            Arrays that agree in every other axis.

        Returns
        -------
        ArrayT
            The joined array.
        """
        ...

    def stack(self, arrays: Sequence[ArrayT], axis: int, /) -> ArrayT:
        """
        Join arrays along a new axis.

        Parameters
        ----------
        arrays : Sequence[ArrayT]
            Arrays of one shape.
        axis : int
            Position of the new axis in the result.

        Returns
        -------
        ArrayT
            The stacked array.
        """
        ...

    def clip(
        self,
        array: ArrayT,
        minimum: ArrayT | float | None,
        maximum: ArrayT | float | None,
        /,
    ) -> ArrayT:
        """
        Limit every element to a range.

        Parameters
        ----------
        array : ArrayT
            Array to limit.
        minimum : ArrayT | float | None
            Lower limit; None for no limit.
        maximum : ArrayT | float | None
            Upper limit; None for no limit.

        Returns
        -------
        ArrayT
            The limited array.
        """
        ...


def namespace_of[ArrayT: BoxArray](array: ArrayT) -> ArrayNamespace[ArrayT]:
    """
    Find the module of the library an array comes from, without importing any library.

    Parameters
    ----------
    array : ArrayT
        Array of any library, or of a subclass defined elsewhere.

    Returns
    -------
    ArrayNamespace[ArrayT]
        The top-level module, which is already imported because the array exists.

    Raises
    ------
    TypeError
        If no base class of the array comes from a library with these functions.
    """
    for base in type(array).__mro__:
        module: ModuleType | None = sys.modules.get(base.__module__.partition(".")[0])
        if all(hasattr(module, name) for name in ("concatenate", "stack", "clip")):
            return cast(ArrayNamespace[ArrayT], module)
    raise TypeError(f"{type(array).__name__} is not an array of a supported library")
