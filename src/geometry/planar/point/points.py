"""
Batch of 2D points (N rows, two columns) extending base.Point2DBase.

Validates shape (N, 2), provides column-wise x/y, convex hull helpers, and
Shapely polygon access when the collection is interpreted as a boundary.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import overload

import numpy as np
from array_type import NumericArray
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon

from ...array_types import NumericScalar
from .base import Point2DBase
from .point import Point2D


@dataclass
class Points2D(Point2DBase[NumericArray, Polygon]):
    """
    N points with value of shape (N, 2).

    Each row is (x, y) in pixel coordinates. Optional is_convex_hull selects
    how shapely builds geometry from the rows.

    Attributes
    ----------
    value : NumericArray
        Shape (N, 2) in pixel coordinates.
    is_convex_hull : bool
        If True, shapely uses the convex hull polygon; otherwise vertices
        are used in row order as a ring (see Shapely Polygon semantics).
    """

    is_convex_hull: bool = False

    def __post_init__(self) -> None:
        """
        Coerce to ndarray and validate rank and trailing dimensions.

        Raises
        ------
        ValueError
            If the array is not two-dimensional with two columns.
        """
        v = np.asarray(self.value)
        if v.ndim != 2:
            raise ValueError("coordinates must have shape (n, 2)")
        if v.shape[1] != 2:
            raise ValueError("coordinates must have shape (n, 2)")
        self.value = v

    @property
    def x(self) -> NumericArray:
        """
        All x-coordinates (first column of the value array).

        Returns
        -------
        NumericArray
            Shape (N,).
        """
        return self.value[:, 0]

    @property
    def y(self) -> NumericArray:
        """
        All y-coordinates (second column of the value array).

        Returns
        -------
        NumericArray
            Shape (N,).
        """
        return self.value[:, 1]

    @property
    def area(self) -> NumericScalar:
        """
        Area of the polygon returned by shapely (never negative).

        Returns
        -------
        float
            Geometric area in coordinate units squared.
        """
        return float(self.shapely.area)

    @property
    def center(self) -> Point2D:
        """
        Centroid of the rows (arithmetic mean along axis 0).

        Returns
        -------
        Point2D
            Mean (x, y) as a single point.
        """
        # Summing many float32 rows in their own dtype would be off by whole pixels.
        mean = np.mean(self.value, axis=0, dtype=np.result_type(self.value, np.float64))
        return Point2D(value=mean.astype(np.result_type(self.value, 1.0), copy=False))

    def __repr__(self) -> str:
        return f"Points2D(n={len(self)}, shape={self.value.shape})"

    def __len__(self) -> int:
        return len(self.value)

    @overload
    def __getitem__(self, index: int) -> Point2D: ...

    @overload
    def __getitem__(self, index: slice) -> Points2D: ...

    def __getitem__(
        self,
        index: int | slice,
    ) -> Point2D | Points2D:
        """
        Index or slice rows of the batch.

        Parameters
        ----------
        index : int | slice
            Row index for one Point2D, or slice for a sub-batch.

        Returns
        -------
        Point2D | Points2D
            One point or a new Points2D sharing the same is_convex_hull flag.
        """
        result = self.value[index]
        if isinstance(index, slice):
            return Points2D(value=result, is_convex_hull=self.is_convex_hull)
        return Point2D(value=result)

    @property
    def distance_matrix(self) -> NumericArray:
        """
        Get the distance matrix of the points.

        Returns
        -------
        NumericArray: The distance matrix of the points with shape (n, n).
        """
        return cdist(self.value, self.value, metric="euclidean")

    def append(
        self,
        coord: NumericArray | tuple[NumericScalar, NumericScalar],
    ) -> None:
        """
        Append one (x, y) row in place.

        The dtype of ``value`` is kept, unless it is an integer dtype that cannot hold the coordinate exactly;
        ``value`` is then promoted instead of truncating the coordinate.

        Parameters
        ----------
        coord : NumericArray | tuple[float, float]
            Length-2 coordinate.

        Raises
        ------
        ValueError
            If coord does not resolve to shape (2,).
        """
        row: NumericArray = np.asarray(coord)
        if row.shape != (2,):
            raise ValueError("A coordinate must be a length-2 array or tuple.")
        dtype = self.value.dtype
        with np.errstate(invalid="ignore"):
            is_exact = np.array_equal(row.astype(dtype), row)
        if dtype.kind in "iu" and not is_exact:
            dtype = np.result_type(dtype, row.dtype)
        self.value = np.vstack([self.value, row.astype(dtype)])

    def delete(self, index: int) -> None:
        """
        Remove the point at index along axis 0.

        Parameters
        ----------
        index : int
            Row index to delete.
        """
        self.value = np.delete(self.value, index, axis=0)

    def concat(self, other: Points2D) -> Points2D:
        """
        Stack this batch with another along the row axis (non-destructive).

        Parameters
        ----------
        other : Points2D
            Second collection; is_convex_hull is taken from self.

        Returns
        -------
        Points2D
            Rows of self followed by rows of other.
        """
        return Points2D(
            value=np.vstack([self.value, other.value]),
            is_convex_hull=self.is_convex_hull,
        )

    def __iter__(self) -> Iterator[Point2D]:
        for row in self.value:
            yield Point2D(value=row)

    def __contains__(
        self,
        coord: NumericArray | tuple[NumericScalar, NumericScalar],
    ) -> bool:
        """
        Whether coord exactly matches at least one row.

        Parameters
        ----------
        coord : NumericArray | tuple[float, float]
            Candidate (x, y).

        Returns
        -------
        bool
            True if both x and y of some row equal coord.

        Raises
        ------
        ValueError
            If coord does not resolve to shape (2,).
        """
        candidate = np.asarray(coord)
        if candidate.shape != (2,):
            raise ValueError("A coordinate must be a length-2 array or tuple.")
        return bool(np.any(np.all(self.value == candidate, axis=1)))

    @property
    def convex_hull_points(self) -> NumericArray:
        """
        Vertices of the 2D convex hull in SciPy order.

        Returns
        -------
        NumericArray
            Shape (K, 2) where K is the number of hull vertices.
        """
        convex_hull = ConvexHull(self.value)
        return self.value[convex_hull.vertices]

    @property
    def convex_hull_polygon(self) -> Polygon:
        """
        Convex hull as a Shapely Polygon.

        Returns
        -------
        Polygon
            Closed ring from hull vertices.
        """
        return Polygon(self.convex_hull_points)

    @property
    def shapely(self) -> Polygon:
        """
        Polygon built from these points or from their convex hull.

        When is_convex_hull is True, the hull polygon is returned; otherwise
        rows define the polygon ring in order (see Shapely for degenerate cases).

        Returns
        -------
        Polygon
            Possibly invalid or empty for collinear or duplicate vertices.
        """
        if self.is_convex_hull:
            return self.convex_hull_polygon
        return Polygon(self.value)
