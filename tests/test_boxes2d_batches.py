"""Tests for Boxes2D as a batch on the host: validity, selection, clipping, concatenation, and formats."""

from __future__ import annotations

import subprocess
import sys
from typing import assert_type

import numpy as np
import pytest
from array_type import BoolArray, Float32Array, Float64Array, FloatArray

from geometry.planar import Box2D, Box2dConverter, Box2DFormat, Boxes2D

XYXY_BOXES: Float64Array = np.array(
    [[3.0, 4.0, 13.0, 24.0], [0.5, 1.25, 5.0, 2.0], [100.0, 50.0, 107.0, 53.0]]
)
CANONICAL_FORMATS: list[Box2DFormat] = [
    Box2DFormat.XYXY,
    Box2DFormat.XYWH,
    Box2DFormat.UVWH,
    Box2DFormat.UVAH,
    Box2DFormat.UVSR,
]


def boxes_in(box_format: Box2DFormat) -> Boxes2D[Float64Array]:
    value = Box2dConverter.convert(XYXY_BOXES, Box2DFormat.XYXY, box_format)
    return Boxes2D(value, box_format)


class TestConstruction:
    """Only the shape is checked; values are checked on request."""

    @pytest.mark.parametrize("shape", [(4,), (3, 5), (0,), (2, 4, 3)])
    def test_wrong_shape_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="shape"):
            Boxes2D(np.zeros(shape), Box2DFormat.XYXY)

    def test_batch_of_images(self) -> None:
        boxes = Boxes2D(np.stack([XYXY_BOXES, XYXY_BOXES + 1.0]), Box2DFormat.XYXY)
        assert len(boxes) == 2
        assert boxes.width.shape == (2, 3)
        assert boxes.center.shape == (2, 3, 2)
        assert boxes.is_valid().shape == (2, 3)

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("column", range(4))
    def test_non_finite_values(
        self, box_format: Box2DFormat, bad: float, column: int
    ) -> None:
        value = boxes_in(box_format).value.copy()
        value[1, column] = bad
        boxes = Boxes2D(value, box_format)
        np.testing.assert_array_equal(boxes.is_valid(), [True, False, True])
        with pytest.raises(ValueError, match="finite"):
            boxes.validated()

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_validated_returns_the_boxes(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format)
        assert boxes.validated() is boxes

    def test_empty_batch_is_valid(self) -> None:
        assert len(Boxes2D(np.zeros((0, 4)), Box2DFormat.XYXY).validated()) == 0

    def test_xyxy_order(self) -> None:
        boxes = Boxes2D(
            np.array(
                [[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]]
            ),
            Box2DFormat.XYXY,
        )
        np.testing.assert_array_equal(boxes.is_valid(), [True, False, False])
        with pytest.raises(ValueError, match="x1 must be less than x2"):
            boxes.validated()

    def test_unsigned_integers_do_not_wrap_around(self) -> None:
        value = np.array([[9, 9, 3, 12]], dtype=np.uint8)
        with pytest.raises(ValueError, match="x1 must be less than x2"):
            Boxes2D.register(value, Box2DFormat.XYXY)


class TestRegister:
    """The entry point of earlier versions keeps its checks: extents, not finiteness."""

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_nan_is_accepted(self, box_format: Box2DFormat) -> None:
        value = np.full((1, 4), np.nan)
        assert len(Boxes2D.register(value=value, box2d_format=box_format)) == 1
        assert np.isnan(Box2D.register(value=value[0], box2d_format=box_format).x1)

    def test_empty_box_raises(self) -> None:
        value = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
        with pytest.raises(ValueError, match="for all boxes"):
            Boxes2D.register(value=value, box2d_format=Box2DFormat.XYXY)

    def test_zero_height_has_no_aspect_ratio(self) -> None:
        boxes = Boxes2D(np.array([[0.0, 0.0, 1.0, 0.0]]), Box2DFormat.XYWH)
        with pytest.raises(ZeroDivisionError):
            _ = boxes.aspect_ratio


class TestSelection:
    """Every index but a single row gives boxes in the same format."""

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_mask_and_indices(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format)
        masked = boxes[np.array([True, False, True])]
        ordered = boxes[np.array([2, 0, 2])]
        assert masked.box_format is ordered.box_format is box_format
        np.testing.assert_array_equal(masked.value, boxes.value[[0, 2]])
        np.testing.assert_array_equal(ordered.value, boxes.value[[2, 0, 2]])

    def test_empty_mask_keeps_the_shape(self) -> None:
        assert boxes_in(Box2DFormat.XYXY)[np.zeros(3, dtype=np.bool_)].value.shape == (
            0,
            4,
        )

    def test_leading_axes(self) -> None:
        value = np.stack([XYXY_BOXES, XYXY_BOXES + 1.0])
        boxes = Boxes2D(value, Box2DFormat.XYXY)
        np.testing.assert_array_equal(boxes[1, :].value, value[1])
        images, rows = np.array([0, 1]), np.array([2, 0])
        np.testing.assert_array_equal(boxes[images, rows].value, value[images, rows])

    def test_numpy_integer_reads_one_box(self) -> None:
        box = boxes_in(Box2DFormat.UVSR)[np.int64(1)]
        assert isinstance(box, Box2D)
        assert box.box_format is Box2DFormat.UVSR

    def test_cutting_coordinates_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            boxes_in(Box2DFormat.XYXY)[:, :2]

    def test_iteration_gives_single_boxes(self) -> None:
        boxes = boxes_in(Box2DFormat.XYWH)
        assert [boxes[index].width for index in range(len(boxes))] == [10.0, 4.5, 7.0]


class TestFormats:
    """Conversion between held formats."""

    @pytest.mark.parametrize("source", CANONICAL_FORMATS)
    @pytest.mark.parametrize("target", list(Box2DFormat))
    def test_with_format(self, source: Box2DFormat, target: Box2DFormat) -> None:
        boxes = boxes_in(source)
        converted = boxes.with_format(target)
        assert converted.box_format is target.standardize_format()
        np.testing.assert_array_equal(converted.value, boxes.to_format(target))
        assert (converted is boxes) == (source is target.standardize_format())

    def test_small_integers_are_promoted_before_converting(self) -> None:
        value = np.array([[200, 10, 100, 5]], dtype=np.uint8)
        boxes = Boxes2D.register(value, Box2DFormat.XYWH)
        corners = boxes.to_format(Box2DFormat.XYXY)
        assert corners.dtype == np.float64
        np.testing.assert_array_equal(corners, [[200.0, 10.0, 300.0, 15.0]])

    def test_dtype_is_kept(self) -> None:
        boxes = Boxes2D(XYXY_BOXES.astype(np.float32), Box2DFormat.XYXY)
        for values in (boxes.center, boxes.width, boxes.clipped(9.0, 9.0).value):
            assert values.dtype == np.float32
        assert boxes.aspect_ratio.dtype == np.float64


class TestClipping:
    """Edges are limited to the image."""

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_each_format(self, box_format: Box2DFormat) -> None:
        clipped = boxes_in(box_format)[:2].clipped(width=10.0, height=20.0)
        assert clipped.box_format is box_format
        np.testing.assert_allclose(
            clipped.to_format(Box2DFormat.XYXY),
            [[3.0, 4.0, 10.0, 20.0], [0.5, 1.25, 5.0, 2.0]],
        )

    def test_boxes_outside_become_empty_in_place(self) -> None:
        value = np.array([[-5.0, -5.0, 2.0, 2.0], [50.0, 0.0, 60.0, 5.0]])
        clipped = Boxes2D(value, Box2DFormat.XYXY).clipped(10, 10)
        np.testing.assert_array_equal(
            clipped.value, [[0.0, 0.0, 2.0, 2.0], [10.0, 0.0, 10.0, 5.0]]
        )
        np.testing.assert_array_equal(clipped.is_valid(), [True, False])
        assert value[0, 0] == -5.0

    def test_small_integers_do_not_wrap_around(self) -> None:
        value = np.array([[200, 10, 100, 5]], dtype=np.uint8)
        boxes = Boxes2D.register(value, Box2DFormat.XYWH)
        np.testing.assert_array_equal(
            boxes.clipped(280, 280).value, [[200.0, 10.0, 80.0, 5.0]]
        )

    def test_limits_per_image(self) -> None:
        boxes = Boxes2D(np.tile([0.0, 0.0, 9.0, 9.0], (2, 3, 1)), Box2DFormat.XYXY)
        clipped = boxes.clipped(np.array([[4.0], [6.0]]), np.array([[5.0], [7.0]]))
        np.testing.assert_array_equal(clipped.x2, [[4.0] * 3, [6.0] * 3])
        np.testing.assert_array_equal(clipped.y2, [[5.0] * 3, [7.0] * 3])


class TestConcatenation:
    """Batches join in the format of the first."""

    def test_formats_are_unified(self) -> None:
        joined = Boxes2D.concatenate([boxes_in(each) for each in CANONICAL_FORMATS])
        assert joined.box_format is Box2DFormat.XYXY
        np.testing.assert_allclose(joined.value, np.tile(XYXY_BOXES, (5, 1)))

    def test_only_part_is_returned_itself(self) -> None:
        boxes = boxes_in(Box2DFormat.UVAH)
        assert Boxes2D.concatenate([boxes]) is boxes

    def test_no_parts_raises(self) -> None:
        parts: list[Boxes2D[Float64Array]] = []
        with pytest.raises(ValueError, match="at least one"):
            Boxes2D.concatenate(parts)

    def test_array_subclass_is_supported(self) -> None:
        class Tagged(np.ndarray[tuple[int, ...], np.dtype[np.float64]]):
            """Array subclass defined outside NumPy."""

        boxes = Boxes2D.register(XYXY_BOXES.view(Tagged), Box2DFormat.XYXY)
        assert len(Boxes2D.concatenate([boxes, boxes])) == 6


def test_numpy_batch_is_typed_as_numpy() -> None:
    boxes = boxes_in(Box2DFormat.XYXY)
    assert_type(boxes.x1, Float64Array)
    assert_type(boxes.center, Float64Array)
    assert_type(boxes.to_format(Box2DFormat.XYWH), Float64Array)
    assert_type(boxes.is_valid(), BoolArray)
    assert_type(boxes[boxes.is_valid()], Boxes2D[Float64Array])
    assert_type(boxes[0], Box2D)
    assert_type(boxes.clipped(5.0, 5.0).value, Float64Array)
    assert_type(Boxes2D.concatenate([boxes, boxes]), Boxes2D[Float64Array])
    single = Boxes2D(XYXY_BOXES.astype(np.float32), Box2DFormat.XYXY)
    assert_type(single.width, Float32Array)
    either: list[Boxes2D[FloatArray]] = [boxes, single]
    assert len(either) == 2


def test_import_does_not_load_torch() -> None:
    code = "import sys, geometry; sys.exit('torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": "src"})


def test_iou_of_several_images_raises() -> None:
    boxes = Boxes2D(np.tile(XYXY_BOXES[0], (2, 5, 1)), Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="iou requires boxes of shape"):
        boxes.iou(boxes)
