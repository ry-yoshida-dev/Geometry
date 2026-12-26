"""
Single bounding box in UVWH (center + size) format.

The value array has length 4: center x, center y, width, height in absolute
pixel coordinates. Width and height must be strictly positive.
"""

from dataclasses import dataclass

import numpy as np
from array_type import NumericArray

from ....array_types import NumericScalar
from ..box import Box2D
from ..format import Box2DFormat


@dataclass
class Box2D_UVWH(Box2D):
    """
    UVWH format: center (u, v) plus width and height.

    Coordinate layout
    -----------------
    value has shape (4,) in row order:

        u, v, width, height

    u and v are the center in image coordinates (x right, y down). Edges are
    computed directly from the center and half the size.

    Attributes
    ----------
    value : NumericArray
        Bounding box as u, v, width, height.

    Raises
    ------
    ValueError
        If width <= 0 or height <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"width and height must be greater than 0, but got width={self.width} and height={self.height}"
            )

    @property
    def box_format(self) -> Box2DFormat:
        """
        Canonical format tag for this representation.

        Returns
        -------
        Box2DFormat
            The canonical format tag for this representation.
        """
        return Box2DFormat.UVWH

    @property
    def width(self) -> NumericScalar:
        """
        Width of the box (horizontal extent).

        Returns
        -------
        NumericScalar
            Index 2 of value.
        """
        return self._component(2)

    @property
    def height(self) -> NumericScalar:
        """
        Height of the box (vertical extent).

        Returns
        -------
        NumericScalar
            Index 3 of value.
        """
        return self._component(3)

    @property
    def x1(self) -> NumericScalar:
        """
        Left edge: u - width / 2.

        Returns
        -------
        NumericScalar
            Minimum x in pixel coordinates.
        """
        return self._component(0) - self.width / 2

    @property
    def y1(self) -> NumericScalar:
        """
        Top edge: v - height / 2.

        Returns
        -------
        NumericScalar
            Minimum y in pixel coordinates.
        """
        return self._component(1) - self.height / 2

    @property
    def x2(self) -> NumericScalar:
        """
        Right edge: u + width / 2.

        Returns
        -------
        NumericScalar
            Maximum x in pixel coordinates.
        """
        return self._component(0) + self.width / 2

    @property
    def y2(self) -> NumericScalar:
        """
        Bottom edge: v + height / 2.

        Returns
        -------
        NumericScalar
            Maximum y in pixel coordinates.
        """
        return self._component(1) + self.height / 2

    @property
    def y_max(self) -> NumericScalar:
        """
        Maximum y-coordinate of the box (same as y2).

        Returns
        -------
        NumericScalar
            Bottom y of the rectangle.
        """
        return self.y2

    @property
    def area(self) -> NumericScalar:
        """
        Area of the axis-aligned rectangle.

        Returns
        -------
        NumericScalar
            width times height.
        """
        return self.width * self.height

    @property
    def center(self) -> NumericArray:
        """
        Center (cx, cy) of the bounding box.

        Returns
        -------
        NumericArray
            Shape (2,): a copy of u, v.
        """
        return np.array(self.value[:2], dtype=np.result_type(self.value, 1.0))
