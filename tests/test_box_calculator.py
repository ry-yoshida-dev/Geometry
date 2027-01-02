"""Tests for BboxCalculator against areas measured by Shapely, and for degenerate boxes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from array_type import Float64Array, FloatArray, NumericArray
from shapely.geometry import Polygon

from geometry.planar import BboxCalculator, Box2DFormat


def random_boxes(count: int, seed: int) -> Float64Array:
    generator = np.random.default_rng(seed)
    corners = generator.uniform(0.0, 20.0, (count, 2))
    sizes = generator.uniform(0.5, 20.0, (count, 2))
    return np.hstack([corners, corners + sizes])


def rectangle(box: Float64Array) -> Polygon:
    left, top, right, bottom = box.tolist()
    return Polygon([(left, top), (right, top), (right, bottom), (left, bottom)])


def iou(first: Float64Array, second: Float64Array) -> float:
    one, other = rectangle(first), rectangle(second)
    return float((one & other).area / (one | other).area)


def giou(first: Float64Array, second: Float64Array) -> float:
    one, other = rectangle(first), rectangle(second)
    union = one | other
    enclosing = union.envelope.area
    return iou(first, second) - (enclosing - union.area) / enclosing


def diou(first: Float64Array, second: Float64Array) -> float:
    one, other = rectangle(first), rectangle(second)
    left, top, right, bottom = (one | other).bounds
    squared_diagonal = (right - left) ** 2 + (bottom - top) ** 2
    distance = one.centroid.distance(other.centroid)
    return iou(first, second) - distance**2 / squared_diagonal


def expanded(box: Float64Array, scale: float) -> Float64Array:
    margin = scale * np.array([box[2] - box[0], box[3] - box[1]])
    return np.concatenate([box[:2] - margin, box[2:] + margin])


def buffered_iou(first: Float64Array, second: Float64Array) -> float:
    return iou(expanded(first, 0.1), expanded(second, 0.1))


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (BboxCalculator.compute_iou, iou),
        (BboxCalculator.compute_giou, giou),
        (BboxCalculator.compute_diou, diou),
        (BboxCalculator.compute_biou, buffered_iou),
    ],
)
def test_metric_matches_measured_areas(
    metric: Callable[[NumericArray, NumericArray], FloatArray],
    expected: Callable[[Float64Array, Float64Array], float],
) -> None:
    first, second = random_boxes(8, seed=0), random_boxes(11, seed=1)
    np.testing.assert_allclose(
        metric(first, second),
        [[expected(one, other) for other in second] for one in first],
        atol=1e-12,
    )


def test_soft_biou_expands_both_boxes_by_the_first_confidence() -> None:
    first, second = random_boxes(5, seed=2), random_boxes(7, seed=3)
    confidences = np.linspace(0.1, 1.0, 5)
    expected = [
        [
            iou(
                expanded(one, 0.25 * (1 - confidence)),
                expanded(other, 0.5 * (1 - confidence)),
            )
            for other in second
        ]
        for one, confidence in zip(first, confidences, strict=True)
    ]
    np.testing.assert_allclose(
        BboxCalculator.compute_soft_biou(first, second, confidences),
        expected,
        atol=1e-12,
    )


def test_giou_of_a_small_normalized_box_with_itself_is_one() -> None:
    boxes = np.array([[0.1, 0.1, 0.1002, 0.1002]])
    np.testing.assert_allclose(BboxCalculator.compute_giou(boxes, boxes), 1.0)


def test_zero_area_boxes_do_not_give_nan() -> None:
    point = np.array([[5.0, 5.0, 5.0, 5.0]])
    np.testing.assert_array_equal(BboxCalculator.compute_ciou(point, point), 0.0)
    np.testing.assert_array_equal(
        BboxCalculator.compute_soft_biou(point, point, np.array([0.5])), 0.0
    )


@pytest.mark.parametrize(
    ("box_format", "box"),
    [
        (Box2DFormat.XYXY, [200, 100, 250, 180]),
        (Box2DFormat.XYWH, [200, 100, 50, 80]),
    ],
)
def test_centers_of_small_integers_do_not_wrap_around(
    box_format: Box2DFormat, box: list[int]
) -> None:
    centers = BboxCalculator.get_box_centers(np.array([box], np.uint8), box_format)
    np.testing.assert_array_equal(centers, [[225.0, 140.0]])


def test_ciou_uses_the_ratio_of_sides_of_reversed_boxes() -> None:
    """Swapping both corners of a box keeps width / height, so the aspect term stays zero."""
    box = np.array([[0.0, 0.0, 10.0, 20.0]])
    reversed_box = np.array([[10.0, 20.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        BboxCalculator.compute_ciou(box, reversed_box),
        BboxCalculator.compute_diou(box, reversed_box),
        atol=1e-15,
    )
