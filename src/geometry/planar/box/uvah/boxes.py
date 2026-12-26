"""
Batch of bounding boxes in UVAH (center, aspect ratio, height) format.

Each row has length 4: center x, center y, aspect ratio (width / height),
height in absolute pixel coordinates. Aspect ratio and height must be strictly
positive for every box, so degenerate boxes cannot be held.
"""

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, NumericArray

from ..boxes import Boxes2D
from ..format import Box2DFormat


@dataclass
class Boxes2D_UVAH(Boxes2D):
    """
    UVAH format: center (u, v), aspect ratio a = width / height, and height h per row.

    Coordinate layout
    -----------------
    value has shape (N, 4). Each row is:

        u, v, a, h

    Width is a * h and area is a * h * h; the aspect ratio is read directly.

    Attributes
    ----------
    value : NumericArray
        Bounding boxes as u, v, a, h per row.

    Raises
    ------
    ValueError
        If any a <= 0 or h <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.any(self.value[:, 2] <= 0) or np.any(self.value[:, 3] <= 0):
            raise ValueError(
                "aspect ratio and height must be greater than 0 for all boxes"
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
    def width(self) -> NumericArray:
        """
        Width of each box: a * h.

        Returns
        -------
        NumericArray
            Shape (N,) — width in pixels per row.
        """
        return self.value[:, 2] * self.value[:, 3]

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
        Left edge of each box: u - a * h / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum x per row.
        """
        return self.value[:, 0] - self.width / 2

    @property
    def y1(self) -> NumericArray:
        """
        Top edge of each box: v - h / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum y per row.
        """
        return self.value[:, 1] - self.value[:, 3] / 2

    @property
    def x2(self) -> NumericArray:
        """
        Right edge of each box: u + a * h / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — maximum x per row.
        """
        return self.value[:, 0] + self.width / 2

    @property
    def y2(self) -> NumericArray:
        """
        Bottom edge of each box: v + h / 2.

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
        Area of each axis-aligned rectangle: a * h * h.

        Returns
        -------
        NumericArray
            Shape (N,) — area in square pixels per row.
        """
        return self.width * self.value[:, 3]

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

    @property
    def aspect_ratio(self) -> FloatArray:
        """
        Aspect ratio width / height of each box, read directly.

        Returns
        -------
        FloatArray
            Shape (N,) — the stored a per row as float64; never raises since a > 0 is validated.
        """
        return self.value[:, 2].astype(np.float64)
