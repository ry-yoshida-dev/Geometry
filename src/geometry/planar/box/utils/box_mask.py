from typing import Protocol, Self


class BoxMask(Protocol):
    """Result of comparing coordinates: a Python ``bool``, a boolean NumPy array or a boolean tensor."""

    def __and__(self, other: Self, /) -> Self: ...

    def __or__(self, other: Self, /) -> Self: ...
