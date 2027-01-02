"""Tests for crop_slice on single and batched 2D boxes."""

from __future__ import annotations

from typing import assert_type

import numpy as np
import pytest

from geometry.planar.box import Box2D, Box2DFormat, Boxes2D, CropSlice


class TestBox2DCropSlice:
    """Cropping with a single box."""

    def test_xyxy_crop_slice_matches_edges(self) -> None:
        box = Box2D.register(
            value=np.array([2.0, 3.0, 7.0, 9.0]), box2d_format=Box2DFormat.XYXY
        )
        assert_type(box.crop_slice, CropSlice)
        assert box.crop_slice == (slice(3, 9), slice(2, 7))

    def test_xywh_crop_slice_crops_expected_shape(self) -> None:
        box = Box2D.register(
            value=np.array([2, 3, 5, 6]), box2d_format=Box2DFormat.XYWH
        )
        image = np.zeros((20, 20))
        assert image[box.crop_slice].shape == (6, 5)

    def test_edge_at_origin_is_accepted(self) -> None:
        box = Box2D.register(
            value=np.array([0.0, 0.0, 4.0, 4.0]), box2d_format=Box2DFormat.XYXY
        )
        assert box.crop_slice == (slice(0, 4), slice(0, 4))

    @pytest.mark.parametrize(
        "value",
        [
            np.array([-5.0, 0.0, 10.0, 10.0]),
            np.array([0.0, -5.0, 10.0, 10.0]),
            np.array([-5.0, -5.0, 10.0, 10.0]),
        ],
    )
    def test_negative_edge_raises(self, value: np.ndarray) -> None:
        box = Box2D.register(value=value, box2d_format=Box2DFormat.XYXY)
        with pytest.raises(ValueError, match="non-negative"):
            _ = box.crop_slice


class TestBoxes2DCropSlice:
    """Cropping with a batch of boxes."""

    def test_crop_slices_match_each_row(self) -> None:
        boxes = Boxes2D.register(
            value=np.array([[2.0, 3.0, 7.0, 9.0], [0.0, 0.0, 4.0, 4.0]]),
            box2d_format=Box2DFormat.XYXY,
        )
        assert boxes.crop_slice == [
            (slice(3, 9), slice(2, 7)),
            (slice(0, 4), slice(0, 4)),
        ]

    def test_crop_slices_are_python_ints(self) -> None:
        boxes = Boxes2D.register(
            value=np.array([[2, 3, 5, 6]]), box2d_format=Box2DFormat.XYWH
        )
        assert_type(boxes.crop_slice, list[CropSlice])
        y_slice, x_slice = boxes.crop_slice[0]
        assert_type(y_slice.start, int)
        assert_type(x_slice.stop, int)
        for bound in (y_slice.start, y_slice.stop, x_slice.start, x_slice.stop):
            assert type(bound) is int

    def test_negative_edge_reports_offending_rows(self) -> None:
        boxes = Boxes2D.register(
            value=np.array(
                [[0.0, 0.0, 4.0, 4.0], [-3.0, 1.0, 5.0, 5.0], [1.0, -2.0, 5.0, 5.0]]
            ),
            box2d_format=Box2DFormat.XYXY,
        )
        with pytest.raises(ValueError, match=r"rows \[1, 2\]"):
            _ = boxes.crop_slice


def test_nan_edges_raise() -> None:
    value = np.array([[0.0, 0.0, 5.0, 5.0], [0.0, 1.0, np.nan, 5.0]])
    with pytest.raises(ValueError, match=r"rows \[1\] have NaN"):
        _ = Boxes2D(value, Box2DFormat.XYXY).crop_slice


@pytest.mark.parametrize("edge", [np.inf, 1e30])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_far_edges_reach_the_end_of_the_image(
    edge: float, dtype: type[np.floating]
) -> None:
    boxes = Boxes2D(np.array([[2.0, 1.0, edge, edge]], dtype), Box2DFormat.XYXY)
    assert np.zeros((10, 20))[boxes.crop_slice[0]].shape == (9, 18)


def test_infinite_left_edge_raises() -> None:
    boxes = Boxes2D(np.array([[-np.inf, 0.0, 5.0, 5.0]]), Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="non-negative"):
        _ = boxes.crop_slice


@pytest.mark.filterwarnings("error")
def test_half_precision_edges() -> None:
    boxes = Boxes2D(np.array([[2.0, 1.0, 5.0, np.inf]], np.float16), Box2DFormat.XYXY)
    assert np.zeros((10, 20))[boxes.crop_slice[0]].shape == (9, 3)
