"""
Single bounding box in UVAH (center, aspect ratio, height) format.

The value array has length 4: center x, center y, aspect ratio (width /
height), height in absolute pixel coordinates. Aspect ratio and height must be
strictly positive, so degenerate boxes cannot be held.
"""

from dataclasses import dataclass

import numpy as np
from array_type import NumericArray

from ....array_types import NumericScalar
from ..box import Box2D
from ..format import Box2DFormat


@dataclass
class Box2D_UVAH(Box2D):
    """
    UVAH format: center (u, v), aspect ratio a = width / height, and height h.

    Coordinate layout
    -----------------
    value has shape (4,) in row order:

        u, v, a, h

    Width is a * h and area is a * h * h; the aspect ratio is read directly.

    Attributes
    ----------
    value : NumericArray
        Bounding box as u, v, a, h.

    Raises
    ------
    ValueError
        If a <= 0 or h <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self._component(2) <= 0 or self.height <= 0:
            raise ValueError(
                f"aspect ratio and height must be greater than 0, but got aspect ratio={self._component(2)} and height={self.height}"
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
        return Box2DFormat.UVAH

    @property
    def width(self) -> NumericScalar:
        """
        Width of the box: a * h.

        Returns
        -------
        NumericScalar
            Width in pixels.
        """
        return self._component(2) * self.height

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
        Left edge: u - a * h / 2.

        Returns
        -------
        NumericScalar
            Minimum x in pixel coordinates.
        """
        return self._component(0) - self.width / 2

    @property
    def y1(self) -> NumericScalar:
        """
        Top edge: v - h / 2.

        Returns
        -------
        NumericScalar
            Minimum y in pixel coordinates.
        """
        return self._component(1) - self.height / 2

    @property
    def x2(self) -> NumericScalar:
        """
        Right edge: u + a * h / 2.

        Returns
        -------
        NumericScalar
            Maximum x in pixel coordinates.
        """
        return self._component(0) + self.width / 2

    @property
    def y2(self) -> NumericScalar:
        """
        Bottom edge: v + h / 2.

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
        Area of the axis-aligned rectangle: a * h * h.

        Returns
        -------
        NumericScalar
            Area in square pixels.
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

    @property
    def aspect_ratio(self) -> float:
        """
        Aspect ratio width / height, read directly from the box.

        Returns
        -------
        float
            The stored aspect ratio a; never raises since a > 0 is validated.
        """
        return float(self._component(2))
