"""Integer coordinates must give the results of the same floating-point coordinates."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from geometry.planar import (
    Box2DFormat,
    Boxes2D,
    Line2D,
    Lines2D,
    Point2D,
    PolarCoordinate,
    Vector2D,
    Vector2DPair,
)
from geometry.spatial import Line3D, Lines3D, Point3D, Points3D, Vector3D
from geometry.utils.integer_widener import IntegerWidener

FAR = 60000  # Its square does not fit in 32 bits.


def test_box_edges_beyond_the_dtype() -> None:
    value = np.array([[200, 100, 100, 200]], np.uint8)
    boxes = Boxes2D.register(value, Box2DFormat.XYWH)
    np.testing.assert_array_equal(boxes.x2, [300])
    np.testing.assert_array_equal(boxes.y2, [300])


@pytest.mark.parametrize("box_format", [Box2DFormat.XYXY, Box2DFormat.XYWH])
def test_box_area_beyond_the_dtype(box_format: Box2DFormat) -> None:
    boxes = Boxes2D.register(np.array([[0, 0, FAR, FAR]], np.int32), box_format)
    np.testing.assert_array_equal(boxes.area, [FAR**2])
    assert boxes[0].area == FAR**2


def test_unsigned_points() -> None:
    first, second = np.array([1, 200], np.uint8), np.array([3, 100], np.uint8)
    np.testing.assert_array_equal((Point2D(first) - Point2D(second)).value, [-2, 100])
    np.testing.assert_array_equal(Point2D(first) + Point2D(second), [4, 300])
    np.testing.assert_array_equal(Point2D(first) * 2, [2, 400])


def test_unsigned_spatial_points() -> None:
    first, second = np.array([1, 200, 0], np.uint8), np.array([3, 100, 0], np.uint8)
    difference, total = [-2, 100, 0], [4, 300, 0]
    np.testing.assert_array_equal((Point3D(first) - Point3D(second)).value, difference)
    np.testing.assert_array_equal((Point3D(first) + Point3D(second)).value, total)
    batch, other = Points3D(first[None]), Points3D(second[None])
    np.testing.assert_array_equal((batch - other).value, [difference])
    np.testing.assert_array_equal((batch + other).value, [total])
    np.testing.assert_array_equal((batch * 2).value, [[2, 400, 0]])


def test_unsigned_lines() -> None:
    planar = np.array([[3, 4], [0, 0]], np.uint16)
    spatial = np.array([[3, 4, 0], [0, 0, 0]], np.uint16)
    assert Line2D(planar).length == pytest.approx(5.0)
    assert Line3D(spatial).length == pytest.approx(5.0)
    np.testing.assert_allclose(Lines2D(planar[None]).length, [5.0])
    np.testing.assert_allclose(Lines3D(spatial[None]).length, [5.0])


def test_long_planar_vectors() -> None:
    along_x = Vector2D(np.array([2**16, 0], np.int32))
    along_y = Vector2D(np.array([0, 2**16], np.int32))
    pair = Vector2DPair(along_x, along_y)
    assert pair.cross_product == 2**32
    assert not pair.is_parallel
    assert Vector2DPair(along_x, along_x).dot_product == 2**32
    assert not along_x.is_orthogonal(along_x)


def test_long_spatial_vectors() -> None:
    along_x = Vector3D(np.array([2**16, 0, 0], np.int32))
    along_y = Vector3D(np.array([0, 2**16, 0], np.int32))
    np.testing.assert_array_equal(along_x.cross(along_y).value, [0, 0, 2**32])
    assert not along_x.is_parallel(along_y)
    assert along_x @ along_x == 2**32
    assert not along_x.is_orthogonal(along_x)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32])
def test_polar_coordinate(dtype: type[np.integer]) -> None:
    scale = 1 if dtype is np.uint8 else 10**4
    polar = PolarCoordinate.from_uv(
        np.array([30 * scale], dtype), np.array([40 * scale], dtype)
    )
    np.testing.assert_allclose(polar.radius, [50.0 * scale], rtol=1e-12)
    np.testing.assert_allclose(polar.radian, np.arctan2([4.0], [3.0]), rtol=1e-12)


def test_widener_leaves_other_values_alone() -> None:
    single = np.ones(2, np.float32)
    pixels = np.ones(2, np.int32)
    assert IntegerWidener.for_product(single) is single
    assert IntegerWidener.for_sum(pixels) is pixels
    assert IntegerWidener.for_sum(7) == 7


def test_floating_operand_decides_the_dtype() -> None:
    pixels, shift = np.array([1, 200], np.uint8), np.array([0.5, 0.25], np.float32)
    total = Point2D(pixels) + Point2D(shift)
    np.testing.assert_array_equal(total, [1.5, 200.25])
    assert total.dtype == np.float32
    half = cast(float, np.float32(0.5))
    assert (Point2D(pixels) * half).dtype == np.float32
