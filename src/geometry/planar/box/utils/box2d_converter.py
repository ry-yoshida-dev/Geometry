from typing import cast

import numpy as np
from array_type import FloatArray, NumericArray

from ..format import Box2DFormat
from .array_namespace import namespace_of
from .box_array import BoxArray
from .box_geometry import BoxGeometry


class Box2dConverter:
    """
    Converts boxes between every pair of :class:`Box2DFormat` layouts.

    Aliases (e.g. TLBR, CXCYWH) are accepted. The formulas are those of :class:`BoxGeometry`, which reads the source
    columns directly, without routing through an intermediate layout, so no rounding is added beyond what the target
    format itself requires.

    :meth:`convert` works on any :class:`BoxArray`, such as NumPy arrays and ``torch.Tensor``, and keeps the input's
    library, device and floating dtype. :meth:`convert_format` is the NumPy entry point that also accepts integer
    arrays statically and can return integers.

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
            library, device and shape. Floating dtypes are kept; integer NumPy arrays are promoted to float64, and
            integer tensors the way their library multiplies them by a Python float (torch: the default floating
            dtype).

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
        if source_format.standardize_format() is target_format.standardize_format():
            return boxes

        boxes = Box2dConverter._as_floating(boxes)
        columns = BoxGeometry.of_array(boxes, source_format).columns_in(target_format)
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
        if input_format.standardize_format() is output_format.standardize_format():
            same: NumericArray = np.asarray(boxes)
            return same.astype(np.int32) if as_int else same
        # Integer arrays do not satisfy BoxArray statically, and convert promotes them to a floating dtype.
        array = cast(FloatArray, np.asarray(boxes))
        result: NumericArray = Box2dConverter.convert(
            array, input_format, output_format
        )
        return result.astype(np.int32) if as_int else result

    @staticmethod
    def centers[ArrayT: BoxArray](boxes: ArrayT, box_format: Box2DFormat) -> ArrayT:
        """
        Compute the center coordinates of boxes of any array library, on their device.

        Parameters
        ----------
        boxes : ArrayT
            Boxes of shape (..., 4).
        box_format : Box2DFormat
            Format of ``boxes``. Aliases are accepted.

        Returns
        -------
        ArrayT
            New array of (center x, center y), shape (..., 2), in the floating dtype of ``boxes`` (float64 for integer NumPy
            arrays).
        """
        boxes = Box2dConverter._as_floating(boxes)
        geometry = BoxGeometry.of_array(boxes, box_format)
        return namespace_of(boxes).stack((geometry.center_x, geometry.center_y), -1)

    @staticmethod
    def _as_floating[ArrayT: BoxArray](boxes: ArrayT) -> ArrayT:
        """
        Promote integer NumPy boxes to float64, so formulas neither overflow nor wrap around.

        Parameters
        ----------
        boxes : ArrayT
            Boxes of any dtype and array library.

        Returns
        -------
        ArrayT
            ``boxes`` itself unless it is an integer NumPy array.
        """
        array: object = boxes
        if isinstance(array, np.ndarray):
            numbers = cast(NumericArray, array)
            if not np.issubdtype(numbers.dtype, np.floating):
                return cast(ArrayT, numbers.astype(np.float64))
        return boxes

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
