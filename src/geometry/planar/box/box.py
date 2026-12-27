from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import NumericArray
from shapely.geometry import Polygon

from ...array_types import NumericScalar
from .crop_slice import CropSlice
from .format import Box2DFormat
from .utils import BboxCalculator, Box2dConverter, BoxGeometry


@dataclass(eq=False)
class Box2D:
    """
    Single bounding box in any :class:`Box2DFormat`, in absolute pixel coordinates (x right, y down).

    A box lives on the host: its quantities are Python numbers. Batches, on any device, are :class:`Boxes2D`.

    Attributes
    ----------
    value : NumericArray
        Shape (4,); the layout is ``box_format``.
    box_format : Box2DFormat
        Format of ``value``. Aliases are accepted and held as their canonical member.

    Raises
    ------
    ValueError
        If ``value`` does not have shape (4,), has no positive extent.
    TypeError
        If ``value`` holds neither integers nor floats.
    """

    value: NumericArray
    box_format: Box2DFormat

    def __post_init__(self) -> None:
        if self.value.shape != (4,):
            raise ValueError(f"box must have shape (4,), but got {self.value.shape}")
        if self.value.dtype.kind not in "iuf":
            raise TypeError(
                f"value must hold integers or floats, but got {self.value.dtype}"
            )
        self.box_format = self.box_format.standardize_format()
        geometry = self._geometry
        if geometry.is_empty():
            raise ValueError(
                f"{geometry.extent_requirement}, but got {self.box_format.value} {self.value.tolist()}"
            )

    @property
    def _geometry(self) -> BoxGeometry[float]:
        first, second, third, fourth = self.value.tolist()
        return BoxGeometry.of_numbers((first, second, third, fourth), self.box_format)

    @property
    def x1(self) -> NumericScalar:
        """
        Left edge (minimum x) of the box.

        Returns
        -------
        NumericScalar
            Minimum x in pixels.
        """
        return self._geometry.x1

    @property
    def y1(self) -> NumericScalar:
        """
        Top edge (minimum y) of the box.

        Returns
        -------
        NumericScalar
            Minimum y in pixels.
        """
        return self._geometry.y1

    @property
    def x2(self) -> NumericScalar:
        """
        Right edge (maximum x) of the box.

        Returns
        -------
        NumericScalar
            Maximum x in pixels.
        """
        return self._geometry.x2

    @property
    def y2(self) -> NumericScalar:
        """
        Bottom edge (maximum y) of the box.

        Returns
        -------
        NumericScalar
            Maximum y in pixels.
        """
        return self._geometry.y2

    @property
    def y_max(self) -> NumericScalar:
        """
        Maximum y-coordinate (same as ``y2``) of the box.

        Returns
        -------
        NumericScalar
            Maximum y in pixels.
        """
        return self._geometry.y2

    @property
    def width(self) -> NumericScalar:
        """
        Width (horizontal extent) of the box.

        Returns
        -------
        NumericScalar
            Width in pixels.
        """
        return self._geometry.width

    @property
    def height(self) -> NumericScalar:
        """
        Height (vertical extent) of the box.

        Returns
        -------
        NumericScalar
            Height in pixels.
        """
        return self._geometry.height

    @property
    def area(self) -> NumericScalar:
        """
        Area of the axis-aligned rectangle of the box.

        Returns
        -------
        NumericScalar
            Area in square pixels.
        """
        return self._geometry.area

    @property
    def center(self) -> NumericArray:
        """
        Center (cx, cy) of the box.

        Returns
        -------
        NumericArray
            Shape (2,), a copy in the floating dtype of ``value`` (float64 for integers).
        """
        geometry = self._geometry
        return np.array(
            [geometry.center_x, geometry.center_y],
            dtype=np.result_type(self.value, 1.0),
        )

    @property
    def aspect_ratio(self) -> float:
        """
        Width divided by height of the box.

        Returns
        -------
        float
            The ratio, read directly from formats that hold it.
        """
        return float(self._geometry.aspect_ratio)

    def to_format(
        self,
        target_format: Box2DFormat,
    ) -> NumericArray:
        """
        Convert this box to another coordinate layout.

        Parameters
        ----------
        target_format : Box2DFormat
            Desired output format (e.g. XYXY or XYWH).

        Returns
        -------
        NumericArray
            Shape (4,) - same box in target_format; value itself when target_format
            has the same canonical format.
        """
        return Box2dConverter.convert_format(
            self.value,
            input_format=self.box_format,
            output_format=target_format,
            as_int=False,
        )

    @property
    def crop_slice(self) -> CropSlice:
        """
        Integer slice pair for cropping a 2D image with NumPy indexing.

        Equivalent to image[yslice, xslice] when image is indexed
        (row, col) as (y, x).

        Returns
        -------
        CropSlice
            (yslice, xslice) from rounded box edges in pixel coordinates.

        Raises
        ------
        ValueError
            If any rounded edge is negative, since NumPy would interpret it
            as an index counted from the end of the image.
        """
        y_min = round(self.y1)
        y_max = round(self.y2)
        x_min = round(self.x1)
        x_max = round(self.x2)
        if min(x_min, y_min, x_max, y_max) < 0:
            raise ValueError(
                f"crop_slice requires non-negative edges, but got x1={x_min}, y1={y_min}, x2={x_max}, y2={y_max}"
            )

        return (slice(y_min, y_max, None), slice(x_min, x_max, None))

    @property
    def shapely(self) -> Polygon:
        """
        Axis-aligned rectangle as a Shapely polygon.

        Returns
        -------
        Polygon
            Closed ring with four corners from XYXY corners.
        """
        x1, y1, x2, y2 = self.to_format(Box2DFormat.XYXY)
        return Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])

    def __repr__(self) -> str:
        box_str = np.array2string(self.value, precision=2, separator=", ")
        return f"{type(self).__name__}(value={box_str}, box_format={self.box_format})"

    def iou(self, other: Box2D) -> float:
        """
        Intersection over union with another box of any format.

        Both boxes are converted to corners internally; a box already in XYXY is
        used without a copy.

        Parameters
        ----------
        other : Box2D
            Box to compare with.

        Returns
        -------
        float
            IoU in [0, 1].
        """
        return float(
            BboxCalculator.compute_iou(
                self.to_format(Box2DFormat.XYXY).reshape(1, 4),
                other.to_format(Box2DFormat.XYXY).reshape(1, 4),
                is_all_combinations=False,
            )[0]
        )

    @classmethod
    def register(cls, value: NumericArray, box2d_format: Box2DFormat) -> Box2D:
        """
        Build a box; the same as calling the class.

        Parameters
        ----------
        value : NumericArray
            Shape (4,) - layout depends on box2d_format.
        box2d_format : Box2DFormat
            Format of ``value``. Aliases are accepted.

        Returns
        -------
        Box2D
            Box holding ``value``.
        """
        return cls(value, box2d_format)
