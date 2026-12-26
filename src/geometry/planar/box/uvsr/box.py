"""
Single bounding box in UVSR (center, area, aspect ratio) format.

The value array has length 4: center x, center y, area (width * height),
aspect ratio (width / height) in absolute pixel coordinates. Area and aspect
ratio must be strictly positive, so degenerate boxes cannot be held.
"""

import math
from dataclasses import dataclass

import numpy as np
from array_type import NumericArray

from ....array_types import NumericScalar
from ..box import Box2D
from ..format import Box2DFormat


@dataclass
class Box2D_UVSR(Box2D):
    """
    UVSR format: center (u, v), area s = width * height, and aspect ratio r = width / height.

    Coordinate layout
    -----------------
    value has shape (4,) in row order:

        u, v, s, r

    Width is sqrt(s * r) and height is sqrt(s / r); area and aspect ratio are
    read directly.

    Attributes
    ----------
    value : NumericArray
        Bounding box as u, v, s, r.

    Raises
    ------
    ValueError
        If s <= 0 or r <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.area <= 0 or self._component(3) <= 0:
            raise ValueError(
                f"area and aspect ratio must be greater than 0, but got area={self.area} and aspect ratio={self._component(3)}"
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
        return Box2DFormat.UVSR

    @property
    def width(self) -> NumericScalar:
        """
        Width of the box: sqrt(s * r).

        Returns
        -------
        NumericScalar
            Width in pixels.
        """
        return math.sqrt(self.area * self._component(3))

    @property
    def height(self) -> NumericScalar:
        """
        Height of the box: sqrt(s / r).

        Returns
        -------
        NumericScalar
            Height in pixels.
        """
        return math.sqrt(self.area / self._component(3))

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
        Area of the axis-aligned rectangle, read directly from the box.

        Returns
        -------
        NumericScalar
            Index 2 of value.
        """
        return self._component(2)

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

    @property
    def aspect_ratio(self) -> float:
        """
        Aspect ratio width / height, read directly from the box.

        Returns
        -------
        float
            The stored aspect ratio r; never raises since r > 0 is validated.
        """
        return float(self._component(3))
