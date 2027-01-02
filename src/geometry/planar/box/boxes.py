from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar, cast, overload

import numpy as np
from array_type import BoolArray, FloatArray, NumericArray
from shapely.geometry import Polygon

from .box import Box2D
from .crop_slice import CropSlice
from .format import Box2DFormat
from .utils import (
    ArrayMask,
    BboxCalculator,
    Box2dConverter,
    BoxArray,
    BoxGeometry,
    BoxIndex,
    BoxMask,
    Selectable,
    namespace_of,
)

# Declared covariant, so Boxes2D[Float64Array] is a Boxes2D[FloatArray]. PEP 695 syntax cannot state variance, and
# inference makes it invariant because of the dataclass's synthesized ``__replace__``.
ArrayT = TypeVar("ArrayT", bound=BoxArray, covariant=True)

_FARTHEST_EDGE = 2.0**62
"""Pixel coordinate beyond every image that int64 and float64 hold exactly."""


@dataclass(eq=False)
class Boxes2D(Generic[ArrayT]):  # noqa: UP046
    """
    Bounding boxes in any :class:`Box2DFormat`, in absolute pixel coordinates (x right, y down).

    The boxes are held as given, without a copy or a conversion, in a NumPy array or in a tensor on any device, and
    every method returns the same kind of array on the same device.

    Only the shape is checked on construction, on every backend, since reading values would make the host wait for
    the device, and clipping or decoding legitimately produces empty boxes that :meth:`is_valid` then filters out.
    Use :meth:`register` for NumPy boxes, or :meth:`validated` for any, where boxes enter from outside. Degenerate boxes follow IEEE 754 arithmetic instead of
    raising; see :class:`Box2dConverter`.

    Type Parameters
    ---------------
    ArrayT
        Kind of floating-point array, such as ``Float64Array`` or ``torch.Tensor``. Integer NumPy arrays work but do
        not satisfy ``BoxArray`` statically, since dividing them changes their type.

    Attributes
    ----------
    value : ArrayT
        Shape (N, 4), or (..., N, 4) for a fixed number of boxes per image; the layout of the last axis is
        ``box_format``.
    box_format : Box2DFormat
        Format of ``value``. Aliases are accepted and held as their canonical member.

    Raises
    ------
    ValueError
        If ``value`` does not have at least two axes, the last one of size 4.
    """

    value: ArrayT
    box_format: Box2DFormat

    def __post_init__(self) -> None:
        shape = tuple(self.value.shape)
        if len(shape) < 2 or shape[-1] != 4:
            raise ValueError(f"boxes must have shape (..., N, 4), but got {shape}")
        self.box_format = self.box_format.standardize_format()

    @property
    def _geometry(self) -> BoxGeometry[ArrayT]:
        return BoxGeometry.of_array(self.value, self.box_format)

    @property
    def x1(self) -> ArrayT:
        """
        Left edge (minimum x) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - minimum x in pixels.
        """
        return self._geometry.x1

    @property
    def y1(self) -> ArrayT:
        """
        Top edge (minimum y) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - minimum y in pixels.
        """
        return self._geometry.y1

    @property
    def x2(self) -> ArrayT:
        """
        Right edge (maximum x) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - maximum x in pixels.
        """
        return self._geometry.x2

    @property
    def y2(self) -> ArrayT:
        """
        Bottom edge (maximum y) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - maximum y in pixels.
        """
        return self._geometry.y2

    @property
    def y_max(self) -> ArrayT:
        """
        Maximum y-coordinate (same as ``y2``) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - maximum y in pixels.
        """
        return self._geometry.y2

    @property
    def width(self) -> ArrayT:
        """
        Width (horizontal extent) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - width in pixels.
        """
        return self._geometry.width

    @property
    def height(self) -> ArrayT:
        """
        Height (vertical extent) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - height in pixels.
        """
        return self._geometry.height

    @property
    def area(self) -> ArrayT:
        """
        Area of the axis-aligned rectangle of each box.

        Returns
        -------
        ArrayT
            Shape (..., N) - area in square pixels.
        """
        return self._geometry.area

    @property
    def center(self) -> ArrayT:
        """
        Center (cx, cy) of each box.

        Returns
        -------
        ArrayT
            Shape (..., N, 2), a copy in the floating dtype of ``value``.
        """
        return Box2dConverter.centers(self.value, self.box_format)

    @property
    def aspect_ratio(self) -> ArrayT:
        """
        Width divided by height of each box.

        Returns
        -------
        ArrayT
            Shape (..., N), read directly from formats that hold it. NumPy ratios are float64 for every dtype of
            ``value``; tensors keep their dtype and give ``inf`` or ``nan`` for zero heights.

        Raises
        ------
        ZeroDivisionError
            If the boxes are held in NumPy, in a format without the ratio, and one has zero height.
        """
        geometry = self._geometry
        value: object = self.value
        if not isinstance(value, np.ndarray):
            return geometry.aspect_ratio
        if self.box_format in (Box2DFormat.UVAH, Box2DFormat.UVSR):
            held = cast(FloatArray, geometry.aspect_ratio)
            return cast(ArrayT, held.astype(np.float64))
        width = cast(FloatArray, geometry.width)
        height = cast(FloatArray, geometry.height)
        if np.any(height == 0):
            raise ZeroDivisionError(
                "Height of at least one box is zero, cannot compute aspect ratio."
            )
        return cast(ArrayT, np.divide(width, height, dtype=np.float64))

    @overload
    def is_valid(self: Boxes2D[FloatArray]) -> BoolArray: ...

    @overload
    def is_valid(self) -> ArrayT: ...

    def is_valid(self) -> BoxMask | ArrayT:
        """
        Tell which boxes are finite and have a positive extent, on their device.

        Returns
        -------
        BoolArray | ArrayT
            Boolean mask of shape (..., N), which :meth:`__getitem__` accepts.
        """
        return self._geometry.is_valid()

    def validated(self) -> Boxes2D[ArrayT]:
        """
        Check that every box is finite and has a positive extent.

        This reads the values, so it waits for the device of a tensor.

        Returns
        -------
        Boxes2D[ArrayT]
            These boxes.

        Raises
        ------
        ValueError
            If a box is not valid.
        """
        geometry = self._geometry
        if not bool(cast(ArrayMask, geometry.is_valid()).all()):
            raise ValueError(
                f"{geometry.extent_requirement}, and every coordinate finite, for all boxes"
            )
        return self

    def to_format(self, target_format: Box2DFormat) -> ArrayT:
        """
        Convert the coordinates to another format.

        Parameters
        ----------
        target_format : Box2DFormat
            Format to return. Aliases are accepted.

        Returns
        -------
        ArrayT
            Array with the shape of ``value``; ``value`` itself when the canonical formats agree.
        """
        return Box2dConverter.convert(self.value, self.box_format, target_format)

    def with_format(self, target_format: Box2DFormat) -> Boxes2D[ArrayT]:
        """
        Hold the same boxes in another format.

        Parameters
        ----------
        target_format : Box2DFormat
            Format to hold. Aliases are accepted.

        Returns
        -------
        Boxes2D[ArrayT]
            These boxes themselves when the canonical formats agree, else a converted copy.
        """
        if target_format.standardize_format() is self.box_format:
            return self
        return Boxes2D(self.to_format(target_format), target_format)

    def clipped[ClippedT: BoxArray](
        self: Boxes2D[ClippedT], width: ClippedT | float, height: ClippedT | float
    ) -> Boxes2D[ClippedT]:
        """
        Limit the edges to an image, ``[0, width]`` by ``[0, height]``.

        Boxes outside the image keep their row and become empty; filter them with :meth:`is_valid`.

        Parameters
        ----------
        width : ClippedT | float
            Image width, or widths that broadcast to (..., N), such as shape (B, 1) for boxes of shape (B, N, 4).
        height : ClippedT | float
            Image height, like ``width``.

        Returns
        -------
        Boxes2D[ClippedT]
            New boxes in the same format.
        """
        namespace = namespace_of(self.value)
        corners = self.to_format(Box2DFormat.XYXY)
        # torch does not mix a number and a tensor as limits in one call.
        edges = [
            namespace.clip(namespace.clip(corners[..., index], 0.0, None), None, limit)
            for index, limit in enumerate((width, height, width, height))
        ]
        clipped = Boxes2D(namespace.stack(edges, -1), Box2DFormat.XYXY)
        return clipped.with_format(self.box_format)

    @staticmethod
    def concatenate[PartT: BoxArray](parts: Sequence[Boxes2D[PartT]]) -> Boxes2D[PartT]:
        """
        Join batches along the first axis, in order.

        Parameters
        ----------
        parts : Sequence[Boxes2D[PartT]]
            Batches of one array library and device; those in another format than the first are converted to it.

        Returns
        -------
        Boxes2D[PartT]
            The only part itself, or the parts joined in the format of the first.

        Raises
        ------
        ValueError
            If ``parts`` is empty.
        """
        if not parts:
            raise ValueError("parts must contain at least one batch of boxes")
        first = parts[0]
        if len(parts) == 1:
            return first
        values = [part.to_format(first.box_format) for part in parts]
        return Boxes2D(namespace_of(first.value).concatenate(values), first.box_format)

    def __len__(self) -> int:
        """
        Get the size of the first axis.

        Returns
        -------
        int
            Number of boxes N for shape (N, 4), number of images for (B, N, 4).
        """
        return self.value.shape[0]

    @overload
    def __getitem__(self: Boxes2D[FloatArray], index: int | np.integer) -> Box2D: ...

    @overload
    def __getitem__(self, index: BoxIndex) -> Boxes2D[ArrayT]: ...

    def __getitem__(
        self, index: int | np.integer | BoxIndex
    ) -> Box2D | Boxes2D[ArrayT]:
        """
        Select one box, or a subset of boxes in the same format.

        Parameters
        ----------
        index : int | np.integer | BoxIndex
            Row of a NumPy batch of shape (N, 4) for one :class:`Box2D`; or a slice, a boolean mask or integer
            indices of the array library, or a tuple of them for the leading axes, for a subset.

        Returns
        -------
        Box2D | Boxes2D[ArrayT]
            One box on the host, or the selected boxes on their device.

        Raises
        ------
        TypeError
            If one box of a device batch is requested, which would wait for the device; copy the batch to NumPy
            first.
        ValueError
            If the selection does not keep whole boxes.
        """
        if isinstance(index, (int, np.integer)):
            value: object = self.value
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    f"one box can only be read from a NumPy batch, but the boxes are {type(value).__name__}"
                )
            return Box2D(cast(NumericArray, value)[index], self.box_format)
        return Boxes2D(
            cast(Selectable[ArrayT], self.value)[index],
            self.box_format,
        )

    def iou(self: Boxes2D[FloatArray], other: Boxes2D[FloatArray]) -> FloatArray:
        """
        Pairwise intersection over union with another batch of any format.

        Both batches are converted to corners internally; a batch already in XYXY
        is used without a copy.

        Parameters
        ----------
        other : Boxes2D[FloatArray]
            Batch of M boxes to compare with.

        Returns
        -------
        FloatArray
            Shape (N, M) - IoU in [0, 1] of every pair.

        Raises
        ------
        ValueError
            If either batch has more axes than (N, 4), such as boxes of several images.
        """
        if self.value.ndim != 2 or other.value.ndim != 2:
            raise ValueError(
                f"iou requires boxes of shape (N, 4), but got {self.value.shape} and {other.value.shape}"
            )
        return BboxCalculator.compute_iou(
            self.to_format(Box2DFormat.XYXY), other.to_format(Box2DFormat.XYXY)
        )

    @property
    def crop_slice(self: Boxes2D[FloatArray]) -> list[CropSlice]:
        """
        Integer slice pairs for cropping a 2D image per box.

        Returns
        -------
        list[CropSlice]
            Length N; each element is (yslice, xslice) for NumPy
            image[yslice, xslice] indexing. An infinite right or bottom edge
            reaches to the end of the image.

        Raises
        ------
        ValueError
            If any edge is NaN, or if any rounded edge of any box is negative,
            since NumPy would interpret it as an index counted from the end of
            the image.
        """
        edges = self.to_format(Box2DFormat.XYXY)
        nan_rows = np.flatnonzero(np.any(np.isnan(edges), axis=1))
        if nan_rows.size > 0:
            raise ValueError(
                f"crop_slice requires edges that are numbers, but rows {nan_rows.tolist()} have NaN edges"
            )
        # Edges beyond every index, such as infinity, mean the end of the image.
        rounded_edges = np.clip(
            np.round(edges).astype(np.float64), -_FARTHEST_EDGE, _FARTHEST_EDGE
        ).astype(np.int64)
        negative_rows = np.flatnonzero(np.any(rounded_edges < 0, axis=1))
        if negative_rows.size > 0:
            raise ValueError(
                f"crop_slice requires non-negative edges, but rows {negative_rows.tolist()} have negative edges"
            )
        return [
            (slice(int(y_min), int(y_max), None), slice(int(x_min), int(x_max), None))
            for x_min, y_min, x_max, y_max in rounded_edges
        ]

    @property
    def shapely(self: Boxes2D[FloatArray]) -> list[Polygon]:
        """
        Axis-aligned rectangle for each box as a Shapely polygon.

        Returns
        -------
        list[Polygon]
            Length N - one closed ring per row.
        """
        xyxy = self.to_format(Box2DFormat.XYXY)
        polys: list[Polygon] = []
        for row in xyxy:
            x1, y1, x2, y2 = row
            polys.append(Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
        return polys

    @staticmethod
    def register(value: NumericArray, box2d_format: Box2DFormat) -> Boxes2D[FloatArray]:
        """
        Build a NumPy batch from boxes that must not be empty.

        Parameters
        ----------
        value : NumericArray
            Shape (N, 4) - layout depends on box2d_format; integers are held as given.
        box2d_format : Box2DFormat
            Format of ``value``. Aliases are accepted.

        Returns
        -------
        Boxes2D[FloatArray]
            Boxes holding ``value``.

        Raises
        ------
        ValueError
            If a box has no positive extent. NaN is accepted; :meth:`validated` rejects it.
        """
        # Integer arrays do not satisfy BoxArray statically.
        boxes = Boxes2D(cast(FloatArray, np.asarray(value)), box2d_format)
        geometry = boxes._geometry
        if bool(cast(ArrayMask, geometry.is_empty()).any()):
            raise ValueError(f"{geometry.extent_requirement} for all boxes")
        return boxes
