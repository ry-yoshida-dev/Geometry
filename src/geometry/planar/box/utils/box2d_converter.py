from typing import TypeIs

import numpy as np
from array_type import FloatArray, NumericArray

from ..format import Box2DFormat
from .box_array import BoxArray


class Box2dConverter:
    """
    Converts boxes between every pair of :class:`Box2DFormat` layouts.

    Aliases (e.g. TLBR, CXCYWH) are standardized first. Each pair of canonical formats has its own formula that
    reads the source columns directly, without routing through an intermediate layout, so no rounding is added
    beyond what the target format itself requires.

    :meth:`convert` works on any :class:`BoxArray`, such as NumPy arrays and ``torch.Tensor``, and keeps the input's
    library, device and floating dtype. :meth:`convert_format` is the NumPy entry point that also accepts integer
    arrays.

    Degenerate boxes follow IEEE 754 arithmetic instead of raising, so converting device tensors never makes the
    host wait to inspect values:

    - Zero height to UVAH or UVSR gives an aspect ratio of ``inf`` (positive width) or ``nan`` (zero width); NumPy
      emits its usual ``RuntimeWarning``.
    - UVAH back to corners: a zero height gives zero width, and ``inf`` aspect ratio times zero height gives
      ``nan``.
    - UVSR back to corners: zero area and zero aspect ratio give ``nan`` height (``0 / 0``), since the height of a
      zero-width box is not recorded.
    - UVAH and UVSR assume non-negative width and height: a box with negative extent does not round-trip.
    """

    @staticmethod
    def convert[ArrayT: BoxArray](
        boxes: ArrayT,
        source_format: Box2DFormat,
        target_format: Box2DFormat,
    ) -> ArrayT:
        """
        Convert boxes of any array library from one format to another, on their device.

        Parameters
        ----------
        boxes : ArrayT
            Boxes of shape (..., 4) in ``source_format``, such as a floating NumPy array or a ``torch.Tensor`` on
            any device.
        source_format : Box2DFormat
            Format of ``boxes``. Aliases are accepted.
        target_format : Box2DFormat
            Format to return. Aliases are accepted.

        Returns
        -------
        ArrayT
            ``boxes`` itself, not a copy, when the canonical formats agree; otherwise a new array of the same
            library, device and shape. Floating dtypes are kept; integer tensors are promoted the way their library
            multiplies them by a Python float (torch: the default floating dtype). For NumPy integer arrays, use
            :meth:`convert_format`, which promotes them to float64.

        Raises
        ------
        ValueError
            If ``boxes`` does not have shape (..., 4).

        Examples
        --------
        >>> boxes = np.array([[10.0, 20.0, 30.0, 40.0]])
        >>> Box2dConverter.convert(boxes, Box2DFormat.XYWH, Box2DFormat.XYXY)
        array([[10., 20., 40., 60.]])
        """
        if len(boxes.shape) == 0 or boxes.shape[-1] != 4:
            raise ValueError(
                f"boxes must have shape (..., 4), but got {tuple(boxes.shape)}"
            )
        source = source_format.standardize_format()
        target = target_format.standardize_format()
        if source is target:
            return boxes

        columns = Box2dConverter._convert_columns(
            (boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]),
            source,
            target,
        )
        # Multiplying by 1.0 allocates the output on the input's device and applies its library's promotion rule.
        result = boxes * 1.0
        for index, column in enumerate(columns):
            result[..., index] = column
        return result

    @staticmethod
    def convert_format(
        boxes: NumericArray,
        input_format: Box2DFormat,
        output_format: Box2DFormat,
        as_int: bool = False,
    ) -> NumericArray:
        """
        Convert NumPy boxes from one format to another.

        Integer inputs are promoted to float64 before conversion; floating inputs keep their dtype so no precision
        is lost. See the class docstring for degenerate boxes.

        Parameters
        ----------
        boxes : NumericArray
            Input bounding boxes with shape (..., 4).
        input_format : Box2DFormat
            Format of input boxes. Aliases are accepted.
        output_format : Box2DFormat
            Desired output format. Aliases are accepted.
        as_int : bool
            Whether to return results cast to int32. Defaults to False.

        Returns
        -------
        NumericArray
            Converted bounding boxes with the same leading shape as boxes; boxes itself when the canonical formats
            agree and as_int is False.

        Raises
        ------
        ValueError
            If boxes does not have shape (..., 4).

        Examples
        --------
        >>> boxes = np.array([[10, 20, 30, 40]])
        >>> Box2dConverter.convert_format(boxes, Box2DFormat.XYWH, Box2DFormat.XYXY)
        array([[10., 20., 40., 60.]])
        """
        array: NumericArray = np.asarray(boxes)
        if input_format.standardize_format() is output_format.standardize_format():
            result: NumericArray = array
        else:
            floating: FloatArray = (
                array
                if Box2dConverter._is_floating(array)
                else array.astype(np.float64)
            )
            result = Box2dConverter.convert(floating, input_format, output_format)
        return result.astype(np.int32) if as_int else result

    @staticmethod
    def _is_floating(array: NumericArray) -> TypeIs[FloatArray]:
        """
        Tell whether a NumPy array has a floating dtype.

        Parameters
        ----------
        array : NumericArray
            Array of any numeric dtype.

        Returns
        -------
        TypeIs[FloatArray]
            True when the dtype is floating.
        """
        return bool(np.issubdtype(array.dtype, np.floating))

    @staticmethod
    def _convert_columns[ArrayT: BoxArray](
        columns: tuple[ArrayT, ArrayT, ArrayT, ArrayT],
        source: Box2DFormat,
        target: Box2DFormat,
    ) -> tuple[ArrayT, ArrayT, ArrayT, ArrayT]:
        """
        Compute the four target columns from the four source columns.

        Parameters
        ----------
        columns : tuple[ArrayT, ArrayT, ArrayT, ArrayT]
            Source columns in ``source`` order.
        source : Box2DFormat
            Canonical source format, different from target.
        target : Box2DFormat
            Canonical target format.

        Returns
        -------
        tuple[ArrayT, ArrayT, ArrayT, ArrayT]
            Target columns in ``target`` order.

        Raises
        ------
        ValueError
            If source or target is not canonical.
        """
        first, second, third, fourth = columns
        match source, target:
            case Box2DFormat.XYXY, Box2DFormat.XYWH:
                return first, second, third - first, fourth - second
            case Box2DFormat.XYXY, _:
                return Box2dConverter._from_center_size(
                    (
                        (first + third) * 0.5,
                        (second + fourth) * 0.5,
                        third - first,
                        fourth - second,
                    ),
                    target,
                )
            case Box2DFormat.XYWH, Box2DFormat.XYXY:
                return first, second, first + third, second + fourth
            case Box2DFormat.XYWH, _:
                return Box2dConverter._from_center_size(
                    (first + third * 0.5, second + fourth * 0.5, third, fourth),
                    target,
                )
            case Box2DFormat.UVWH, _:
                return Box2dConverter._from_center_size(columns, target)
            case Box2DFormat.UVAH, Box2DFormat.UVSR:
                return first, second, third * fourth * fourth, third
            case Box2DFormat.UVAH, _:
                return Box2dConverter._from_center_size(
                    (first, second, third * fourth, fourth), target
                )
            case Box2DFormat.UVSR, Box2DFormat.UVAH:
                return first, second, fourth, (third / fourth) ** 0.5
            case Box2DFormat.UVSR, _:
                return Box2dConverter._from_center_size(
                    (first, second, (third * fourth) ** 0.5, (third / fourth) ** 0.5),
                    target,
                )
            case _:
                raise ValueError(
                    f"source and target must be canonical formats, but got {source} and {target}"
                )

    @staticmethod
    def _from_center_size[ArrayT: BoxArray](
        center_size: tuple[ArrayT, ArrayT, ArrayT, ArrayT],
        target: Box2DFormat,
    ) -> tuple[ArrayT, ArrayT, ArrayT, ArrayT]:
        """
        Compute the four target columns from center x, center y, width and height.

        Parameters
        ----------
        center_size : tuple[ArrayT, ArrayT, ArrayT, ArrayT]
            Center x, center y, width and height.
        target : Box2DFormat
            Canonical target format.

        Returns
        -------
        tuple[ArrayT, ArrayT, ArrayT, ArrayT]
            Target columns in ``target`` order.

        Raises
        ------
        ValueError
            If target is not canonical.
        """
        center_x, center_y, width, height = center_size
        match target:
            case Box2DFormat.XYXY:
                half_width = width * 0.5
                half_height = height * 0.5
                return (
                    center_x - half_width,
                    center_y - half_height,
                    center_x + half_width,
                    center_y + half_height,
                )
            case Box2DFormat.XYWH:
                return center_x - width * 0.5, center_y - height * 0.5, width, height
            case Box2DFormat.UVWH:
                return center_size
            case Box2DFormat.UVAH:
                return center_x, center_y, width / height, height
            case Box2DFormat.UVSR:
                return center_x, center_y, width * height, width / height
            case _:
                raise ValueError(f"target must be a canonical format, but got {target}")

    @staticmethod
    def add_dimension(box: NumericArray) -> NumericArray:
        """
        Add an extra dimension to the array, converting it to a column vector.

        This utility method reshapes a 1D array into a 2D column vector,
        useful for certain matrix operations.

        Parameters
        ----------
        box: NumericArray
            Input array or list

        Returns
        -------
        NumericArray: Reshaped array with shape (N, 1)

        Example:
            >>> box = [1, 2, 3, 4]
            >>> result = Box2dConverter.add_dimension(box)
            >>> print(result.shape)  # (4, 1)
        """
        box = np.asarray(box)
        return box.reshape((-1, 1))
