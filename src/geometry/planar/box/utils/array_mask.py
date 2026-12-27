from typing import Protocol

from .box_mask import BoxMask


class ArrayMask(BoxMask, Protocol):
    """Boolean array of any array library, one element per box."""

    def all(self) -> object:
        """
        Tell whether every element is True.

        Returns
        -------
        object
            Zero-dimensional result to pass to ``bool``, which waits for the device of a tensor.
        """
        ...

    def any(self) -> object:
        """
        Tell whether some element is True.

        Returns
        -------
        object
            Zero-dimensional result to pass to ``bool``, which waits for the device of a tensor.
        """
        ...
