"""Tests for holding boxes in every Box2DFormat and reading geometry from each."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray

from geometry.planar import Box2D, Box2dConverter, Box2DFormat, Boxes2D

XYXY_BOXES: np.ndarray = np.array([[3.0, 4.0, 13.0, 24.0], [0.0, 0.0, 5.0, 2.0]])
CANONICAL_FORMATS: list[Box2DFormat] = [
    Box2DFormat.XYXY,
    Box2DFormat.XYWH,
    Box2DFormat.UVWH,
    Box2DFormat.UVAH,
    Box2DFormat.UVSR,
]


def boxes_in(box_format: Box2DFormat) -> Boxes2D[FloatArray]:
    value = Box2dConverter.convert_format(XYXY_BOXES, Box2DFormat.XYXY, box_format)
    return Boxes2D.register(value=value, box2d_format=box_format)


class TestRegister:
    """Every format and alias is accepted and tagged with the canonical member."""

    @pytest.mark.parametrize("box_format", list(Box2DFormat))
    def test_batch_keeps_value_and_canonical_tag(self, box_format: Box2DFormat) -> None:
        value = Box2dConverter.convert_format(XYXY_BOXES, Box2DFormat.XYXY, box_format)
        boxes = Boxes2D.register(value=value, box2d_format=box_format)
        assert boxes.box_format is box_format.standardize_format()
        assert boxes.value is value

    @pytest.mark.parametrize("box_format", list(Box2DFormat))
    def test_single_keeps_value_and_canonical_tag(
        self, box_format: Box2DFormat
    ) -> None:
        value = Box2dConverter.convert_format(
            XYXY_BOXES[0], Box2DFormat.XYXY, box_format
        )
        box = Box2D.register(value=value, box2d_format=box_format)
        assert box.box_format is box_format.standardize_format()
        np.testing.assert_array_equal(box.value, value)

    @pytest.mark.parametrize("box_format", list(Box2DFormat))
    def test_empty_batch_is_accepted(self, box_format: Box2DFormat) -> None:
        boxes = Boxes2D.register(value=np.zeros((0, 4)), box2d_format=box_format)
        assert len(boxes) == 0
        assert boxes.to_format(Box2DFormat.XYXY).shape == (0, 4)


class TestGeometryAgreesAcrossFormats:
    """Properties computed from each held format match those of the XYXY batch."""

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_batch_properties(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format)
        expected = boxes_in(Box2DFormat.XYXY)
        for name in ("x1", "y1", "x2", "y2", "y_max", "width", "height", "area"):
            np.testing.assert_allclose(
                getattr(boxes, name), getattr(expected, name), err_msg=name
            )
        np.testing.assert_allclose(boxes.center, expected.center)
        np.testing.assert_allclose(boxes.aspect_ratio, expected.aspect_ratio)
        np.testing.assert_allclose(boxes.to_format(Box2DFormat.XYXY), XYXY_BOXES)
        assert boxes.crop_slice == expected.crop_slice
        assert all(
            polygon.equals(reference)
            for polygon, reference in zip(boxes.shapely, expected.shapely, strict=True)
        )

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_single_properties(self, box_format: Box2DFormat) -> None:
        box = boxes_in(box_format)[0]
        expected = boxes_in(Box2DFormat.XYXY)[0]
        assert isinstance(box, Box2D)
        assert isinstance(expected, Box2D)
        for name in ("x1", "y1", "x2", "y2", "y_max", "width", "height", "area"):
            value = getattr(box, name)
            assert type(value) in (int, float), name
            assert value == pytest.approx(getattr(expected, name)), name
        np.testing.assert_allclose(box.center, expected.center)
        assert box.aspect_ratio == pytest.approx(expected.aspect_ratio)
        assert box.crop_slice == expected.crop_slice
        assert box.shapely.equals(expected.shapely)

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_iou(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format)
        others = Boxes2D.register(
            value=np.array([[3.0, 4.0, 13.0, 14.0]]), box2d_format=Box2DFormat.XYXY
        )
        np.testing.assert_allclose(boxes.iou(others), [[0.5], [0.0]])
        box = boxes[0]
        other = others[0]
        assert isinstance(box, Box2D)
        assert isinstance(other, Box2D)
        assert box.iou(other) == pytest.approx(0.5)

    @pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
    def test_indexing_keeps_format(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format)
        subset = boxes[1:]
        assert type(subset) is type(boxes)
        assert boxes[0].box_format is box_format


class TestTargetFormatIsDirect:
    """Reading back the held format returns the stored array without a copy."""

    @pytest.mark.parametrize("box_format", list(Box2DFormat))
    def test_same_format_is_not_copied(self, box_format: Box2DFormat) -> None:
        boxes = boxes_in(box_format.standardize_format())
        assert boxes.to_format(box_format) is boxes.value

    def test_aspect_ratio_is_read_directly(self) -> None:
        uvah = Boxes2D.register(
            value=np.array([[0.0, 0.0, 0.3, 7.0]]), box2d_format=Box2DFormat.UVAH
        )
        uvsr = Boxes2D.register(
            value=np.array([[0.0, 0.0, 9.0, 0.3]]), box2d_format=Box2DFormat.UVSR
        )
        assert uvah.aspect_ratio[0] == 0.3
        assert uvsr.aspect_ratio[0] == 0.3
        assert uvsr.area[0] == 9.0


class TestDegenerateBoxesAreRejected:
    """Each holder requires a positive extent in the terms of its own format."""

    @pytest.mark.parametrize(
        ("value", "box_format"),
        [
            ([0.0, 0.0, 0.0, 1.0], Box2DFormat.UVWH),
            ([0.0, 0.0, 1.0, 0.0], Box2DFormat.CXCYWH),
            ([0.0, 0.0, 0.0, 1.0], Box2DFormat.UVAH),
            ([0.0, 0.0, 1.0, 0.0], Box2DFormat.CXCYAH),
            ([0.0, 0.0, 0.0, 1.0], Box2DFormat.UVSR),
            ([0.0, 0.0, 1.0, 0.0], Box2DFormat.CXCYSR),
            ([0.0, 0.0, -1.0, -1.0], Box2DFormat.UVSR),
        ],
    )
    def test_non_positive_extent_raises(
        self, value: list[float], box_format: Box2DFormat
    ) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            Box2D.register(value=np.array(value), box2d_format=box_format)
        with pytest.raises(ValueError, match="greater than 0"):
            Boxes2D.register(value=np.array([value]), box2d_format=box_format)
