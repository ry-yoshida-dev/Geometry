from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from ....utils.integer_widener import IntegerWidener
from ..format import Box2DFormat
from .box_array import BoxArray
from .box_mask import BoxMask
from .coordinate import Coordinate


@dataclass(eq=False)
class BoxGeometry[CoordinateT: Coordinate]:
    """
    Quantities of boxes computed directly from the four columns of any :class:`Box2DFormat`.

    This is the only place that knows the formulas; ``Box2D``, ``Boxes2D`` and ``Box2dConverter`` read them here.
    Each quantity is computed when read, by the shortest formula of the held format, so no rounding is added beyond
    what the quantity itself requires. Sizes are kept once computed: use an instance for one computation instead of
    keeping it, since it does not notice later writes to the columns.

    Attributes
    ----------
    columns : tuple[CoordinateT, CoordinateT, CoordinateT, CoordinateT]
        The four columns in the order of ``box_format``.
    box_format : Box2DFormat
        Canonical format of ``columns``.
    square_root : Callable[[CoordinateT], CoordinateT]
        Square root for the type of the columns.
    """

    columns: tuple[CoordinateT, CoordinateT, CoordinateT, CoordinateT]
    box_format: Box2DFormat
    square_root: Callable[[CoordinateT], CoordinateT]

    @staticmethod
    def of_array[ArrayT: BoxArray](
        boxes: ArrayT, box_format: Box2DFormat
    ) -> BoxGeometry[ArrayT]:
        """
        Read the columns of an array of boxes as views.

        Parameters
        ----------
        boxes : ArrayT
            Boxes of shape (..., 4).
        box_format : Box2DFormat
            Format of ``boxes``. Aliases are accepted.

        Returns
        -------
        BoxGeometry[ArrayT]
            Geometry whose quantities have the leading shape of ``boxes``.
        """
        return BoxGeometry(
            columns=(boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]),
            box_format=box_format.standardize_format(),
            square_root=lambda column: column**0.5,
        )

    @staticmethod
    def of_numbers(
        box: tuple[float, float, float, float], box_format: Box2DFormat
    ) -> BoxGeometry[float]:
        """
        Read the coordinates of one box as Python numbers.

        Parameters
        ----------
        box : tuple[float, float, float, float]
            The four coordinates.
        box_format : Box2DFormat
            Format of ``box``. Aliases are accepted.

        Returns
        -------
        BoxGeometry[float]
            Geometry of the box; quantities of integer coordinates stay integers where the formula allows.
        """
        return BoxGeometry(
            columns=box,
            box_format=box_format.standardize_format(),
            square_root=math.sqrt,
        )

    def columns_in(
        self, target_format: Box2DFormat
    ) -> tuple[CoordinateT, CoordinateT, CoordinateT, CoordinateT]:
        """
        Compute the four columns of another format.

        Parameters
        ----------
        target_format : Box2DFormat
            Format to return. Aliases are accepted.

        Returns
        -------
        tuple[CoordinateT, CoordinateT, CoordinateT, CoordinateT]
            Columns in the order of ``target_format``.
        """
        match target_format:
            case Box2DFormat.XYXY | Box2DFormat.TLBR:
                return self.x1, self.y1, self.x2, self.y2
            case Box2DFormat.XYWH | Box2DFormat.TLWH:
                return self.x1, self.y1, self.width, self.height
            case Box2DFormat.UVWH | Box2DFormat.CXCYWH:
                return self.center_x, self.center_y, self.width, self.height
            case Box2DFormat.UVAH | Box2DFormat.CXCYAH:
                return self.center_x, self.center_y, self.aspect_ratio, self.height
            case Box2DFormat.UVSR | Box2DFormat.CXCYSR:
                return self.center_x, self.center_y, self.area, self.aspect_ratio

    @cached_property
    def width(self) -> CoordinateT:
        """
        Horizontal extent.

        Returns
        -------
        CoordinateT
            Width in pixels.
        """
        first, _, third, fourth = self.columns
        match self.box_format:
            case Box2DFormat.XYXY:
                return IntegerWidener.for_sum(third) - first
            case Box2DFormat.UVAH:
                return IntegerWidener.for_product(third) * fourth
            case Box2DFormat.UVSR:
                return self.square_root(IntegerWidener.for_product(third) * fourth)
            case _:
                return third

    @cached_property
    def height(self) -> CoordinateT:
        """
        Vertical extent.

        Returns
        -------
        CoordinateT
            Height in pixels.
        """
        _, second, third, fourth = self.columns
        match self.box_format:
            case Box2DFormat.XYXY:
                return IntegerWidener.for_sum(fourth) - second
            case Box2DFormat.UVSR:
                return self.square_root(third / fourth)
            case _:
                return fourth

    @cached_property
    def _half_width(self) -> CoordinateT:
        return self.width * 0.5

    @cached_property
    def _half_height(self) -> CoordinateT:
        return self.height * 0.5

    @property
    def x1(self) -> CoordinateT:
        """
        Left edge.

        Returns
        -------
        CoordinateT
            Minimum x in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY | Box2DFormat.XYWH:
                return self.columns[0]
            case _:
                return self.columns[0] - self._half_width

    @property
    def y1(self) -> CoordinateT:
        """
        Top edge.

        Returns
        -------
        CoordinateT
            Minimum y in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY | Box2DFormat.XYWH:
                return self.columns[1]
            case _:
                return self.columns[1] - self._half_height

    @property
    def x2(self) -> CoordinateT:
        """
        Right edge.

        Returns
        -------
        CoordinateT
            Maximum x in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY:
                return self.columns[2]
            case Box2DFormat.XYWH:
                return IntegerWidener.for_sum(self.columns[0]) + self.width
            case _:
                return self.columns[0] + self._half_width

    @property
    def y2(self) -> CoordinateT:
        """
        Bottom edge.

        Returns
        -------
        CoordinateT
            Maximum y in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY:
                return self.columns[3]
            case Box2DFormat.XYWH:
                return IntegerWidener.for_sum(self.columns[1]) + self.height
            case _:
                return self.columns[1] + self._half_height

    @property
    def center_x(self) -> CoordinateT:
        """
        Horizontal center.

        Returns
        -------
        CoordinateT
            Center x in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY:
                return (self.columns[0] + self.columns[2]) * 0.5
            case Box2DFormat.XYWH:
                return self.columns[0] + self._half_width
            case _:
                return self.columns[0]

    @property
    def center_y(self) -> CoordinateT:
        """
        Vertical center.

        Returns
        -------
        CoordinateT
            Center y in pixels.
        """
        match self.box_format:
            case Box2DFormat.XYXY:
                return (self.columns[1] + self.columns[3]) * 0.5
            case Box2DFormat.XYWH:
                return self.columns[1] + self._half_height
            case _:
                return self.columns[1]

    @property
    def area(self) -> CoordinateT:
        """
        Area of the rectangle.

        Returns
        -------
        CoordinateT
            Area in square pixels.
        """
        match self.box_format:
            case Box2DFormat.UVSR:
                return self.columns[2]
            case _:
                return IntegerWidener.for_product(self.width) * self.height

    @property
    def aspect_ratio(self) -> CoordinateT:
        """
        Width divided by height.

        Returns
        -------
        CoordinateT
            The ratio; ``inf`` or ``nan`` for zero heights in arrays, following IEEE 754.
        """
        match self.box_format:
            case Box2DFormat.UVAH:
                return self.columns[2]
            case Box2DFormat.UVSR:
                return self.columns[3]
            case _:
                return self.width / self.height

    def is_valid(self) -> BoxMask:
        """
        Tell which boxes are finite and have a positive extent, in the terms of the held format.

        Returns
        -------
        BoxMask
            ``bool`` for numbers, else a boolean array with the shape of one column, on its device.
        """
        first, second, third, fourth = self.columns
        # NaN fails every comparison, so each column only needs the bounds that the others do not imply.
        is_valid: BoxMask = (
            (first > -math.inf)
            & (second > -math.inf)
            & (third < math.inf)
            & (fourth < math.inf)
        )
        if self.box_format is Box2DFormat.XYXY:
            return is_valid & (third > first) & (fourth > second)
        return (
            is_valid
            & (first < math.inf)
            & (second < math.inf)
            & (third > 0.0)
            & (fourth > 0.0)
        )

    def is_empty(self) -> BoxMask:
        """
        Tell which boxes have no positive extent, in the terms of the held format.

        Returns
        -------
        BoxMask
            ``bool`` for numbers, else a boolean array with the shape of one column, on its device. Boxes with NaN
            are not reported as empty.
        """
        first, second, third, fourth = self.columns
        if self.box_format is Box2DFormat.XYXY:
            return (third <= first) | (fourth <= second)
        return (third <= 0.0) | (fourth <= 0.0)

    @property
    def extent_requirement(self) -> str:
        """
        What boxes must satisfy not to be empty, for error messages.

        Returns
        -------
        str
            Requirement in the terms of the held format.
        """
        match self.box_format:
            case Box2DFormat.XYXY:
                return "x1 must be less than x2 and y1 less than y2"
            case Box2DFormat.UVAH:
                return "aspect ratio and height must be greater than 0"
            case Box2DFormat.UVSR:
                return "area and aspect ratio must be greater than 0"
            case _:
                return "width and height must be greater than 0"
