"""
Batch of bounding boxes in UVSR (center, area, aspect ratio) format.

Each row has length 4: center x, center y, area (width * height), aspect ratio
(width / height) in absolute pixel coordinates. Area and aspect ratio must be
strictly positive for every box, so degenerate boxes cannot be held.
"""

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, NumericArray

from ..boxes import Boxes2D
from ..format import Box2DFormat


@dataclass
class Boxes2D_UVSR(Boxes2D):
    """
    UVSR format: center (u, v), area s = width * height, and aspect ratio r = width / height per row.

    Coordinate layout
    -----------------
    value has shape (N, 4). Each row is:

        u, v, s, r

    Width is sqrt(s * r) and height is sqrt(s / r); area and aspect ratio are
    read directly.

    Attributes
    ----------
    value : NumericArray
        Bounding boxes as u, v, s, r per row.

    Raises
    ------
    ValueError
        If any s <= 0 or r <= 0 after construction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.any(self.value[:, 2] <= 0) or np.any(self.value[:, 3] <= 0):
            raise ValueError(
                "area and aspect ratio must be greater than 0 for all boxes"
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
    def width(self) -> NumericArray:
        """
        Width of each box: sqrt(s * r).

        Returns
        -------
        NumericArray
            Shape (N,) — width in pixels per row.
        """
        return np.sqrt(self.value[:, 2] * self.value[:, 3])

    @property
    def height(self) -> NumericArray:
        """
        Height of each box: sqrt(s / r).

        Returns
        -------
        NumericArray
            Shape (N,) — height in pixels per row.
        """
        return np.sqrt(self.value[:, 2] / self.value[:, 3])

    @property
    def x1(self) -> NumericArray:
        """
        Left edge of each box: u - width / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum x per row.
        """
        return self.value[:, 0] - self.width / 2

    @property
    def y1(self) -> NumericArray:
        """
        Top edge of each box: v - height / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — minimum y per row.
        """
        return self.value[:, 1] - self.height / 2

    @property
    def x2(self) -> NumericArray:
        """
        Right edge of each box: u + width / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — maximum x per row.
        """
        return self.value[:, 0] + self.width / 2

    @property
    def y2(self) -> NumericArray:
        """
        Bottom edge of each box: v + height / 2.

        Returns
        -------
        NumericArray
            Shape (N,) — maximum y per row.
        """
        return self.value[:, 1] + self.height / 2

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
        Area of each axis-aligned rectangle, read directly.

        Returns
        -------
        NumericArray
            Shape (N,) — column 2 of value.
        """
        return self.value[:, 2]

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
            Shape (N,) — the stored r per row as float64; never raises since r > 0 is validated.
        """
        return self.value[:, 3].astype(np.float64)
