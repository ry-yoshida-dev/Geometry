"""
Batch of bounding boxes in UVWH (center + size) format.

Each row has length 4: center x, center y, width, height in absolute pixel
coordinates. Width and height must be strictly positive for every box.
"""

from dataclasses import dataclass

import numpy as np
from array_type import NumericArray

from ..boxes import Boxes2D
from ..format import Box2DFormat


@dataclass
class Boxes2D_UVWH(Boxes2D):
    """
    UVWH format: center (u, v) plus width and height per row.

    Coordinate layout
    -----------------
    value has shape (N, 4). Each row is:

        u, v, width, height

    u and v are the center in image coordinates (x right, y down). Edges are
    computed directly from the center and half the size.

    Attributes
    ----------
    value : NumericArray
        Bounding boxes as u, v, width, height per row.

    Raises
    ------
    ValueError
        If any width <= 0 or height <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.any(self.width <= 0) or np.any(self.height <= 0):
            raise ValueError("width and height must be greater than 0 for all boxes")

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
    def width(self) -> NumericArray:
        """
        Width of each box (horizontal extent).

        Returns
        -------
        NumericArray
            Shape (N,) — column 2 of value.
        """
        return self.value[:, 2]

    @property
    def height(self) -> NumericArray:
        """
        Height of each box (vertical extent).

        Returns
        -------
        NumericArray
            Shape (N,) — column 3 of value.
        """
        return self.value[:, 3]

    @property
    def x1(self) -> NumericArray:
        """
        Left edge of each box: u - width / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum x per row.
        """
        return self.value[:, 0] - self.value[:, 2] / 2

    @property
    def y1(self) -> NumericArray:
        """
        Top edge of each box: v - height / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum y per row.
        """
        return self.value[:, 1] - self.value[:, 3] / 2

    @property
    def x2(self) -> NumericArray:
        """
        Right edge of each box: u + width / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — maximum x per row.
        """
        return self.value[:, 0] + self.value[:, 2] / 2

    @property
    def y2(self) -> NumericArray:
        """
        Bottom edge of each box: v + height / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — maximum y per row.
        """
        return self.value[:, 1] + self.value[:, 3] / 2

    @property
    def y_max(self) -> NumericArray:
        """
        Maximum y-coordinate of each box (same as y2).

        Returns
        -------
        NumericArray
            Shape (N,) — bottom y per box.
        """
        return self.y2

    @property
    def area(self) -> NumericArray:
        """
        Area of each axis-aligned rectangle.

        Returns
        -------
        NumericArray
            Shape (N,) — width times height per row.
        """
        return self.value[:, 2] * self.value[:, 3]

    @property
    def center(self) -> NumericArray:
        """
        Center (cx, cy) of each bounding box.

        Returns
        -------
        NumericArray
            Shape (N, 2): a copy of u, v per row.
        """
        return np.array(self.value[:, :2], dtype=np.result_type(self.value, 1.0))
