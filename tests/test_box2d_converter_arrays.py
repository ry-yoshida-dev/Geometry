"""Tests for Box2dConverter.convert: exact formulas, dtypes, shapes, and degenerate boxes on NumPy arrays."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from geometry.planar import Box2dConverter, Box2DFormat

# Dyadic values keep every conversion among XYXY, XYWH, and UVWH exact in float64.
XYXY_BOXES: np.ndarray = np.array([[3.0, 4.0, 13.0, 24.0], [0.5, 1.25, 5.0, 2.0]])
EXPECTED: dict[Box2DFormat, np.ndarray] = {
    Box2DFormat.XYXY: XYXY_BOXES,
    Box2DFormat.XYWH: np.array([[3.0, 4.0, 10.0, 20.0], [0.5, 1.25, 4.5, 0.75]]),
    Box2DFormat.UVWH: np.array([[8.0, 14.0, 10.0, 20.0], [2.75, 1.625, 4.5, 0.75]]),
    Box2DFormat.UVAH: np.array([[8.0, 14.0, 0.5, 20.0], [2.75, 1.625, 6.0, 0.75]]),
    Box2DFormat.UVSR: np.array([[8.0, 14.0, 200.0, 0.5], [2.75, 1.625, 3.375, 6.0]]),
}
ALL_PAIRS: list[tuple[Box2DFormat, Box2DFormat]] = list(
    itertools.product(list(Box2DFormat), list(Box2DFormat))
)


class TestFormulas:
    """Every pair, aliases included, gives the closed-form values."""

    @pytest.mark.parametrize(("source", "target"), ALL_PAIRS)
    def test_all_pairs(self, source: Box2DFormat, target: Box2DFormat) -> None:
        converted = Box2dConverter.convert(
            EXPECTED[source.standardize_format()], source, target
        )
        np.testing.assert_allclose(
            converted, EXPECTED[target.standardize_format()], rtol=1e-15
        )

    @pytest.mark.parametrize(
        ("source", "target"),
        list(
            itertools.permutations(
                [Box2DFormat.XYXY, Box2DFormat.XYWH, Box2DFormat.UVWH], 2
            )
        ),
    )
    def test_corner_and_size_formats_are_exact(
        self, source: Box2DFormat, target: Box2DFormat
    ) -> None:
        converted = Box2dConverter.convert(EXPECTED[source], source, target)
        np.testing.assert_array_equal(converted, EXPECTED[target])

    def test_convert_format_matches_convert(self) -> None:
        for source, target in ALL_PAIRS:
            boxes = EXPECTED[source.standardize_format()]
            np.testing.assert_array_equal(
                Box2dConverter.convert_format(boxes, source, target),
                Box2dConverter.convert(boxes, source, target),
            )


class TestArrays:
    """Shapes, dtypes, and copies."""

    def test_same_format_returns_input(self) -> None:
        assert (
            Box2dConverter.convert(XYXY_BOXES, Box2DFormat.XYXY, Box2DFormat.TLBR)
            is XYXY_BOXES
        )

    def test_result_does_not_alias_input(self) -> None:
        boxes = XYXY_BOXES.copy()
        converted = Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.XYWH)
        converted[...] = 0.0
        np.testing.assert_array_equal(boxes, XYXY_BOXES)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize("target", list(Box2DFormat))
    def test_floating_dtype_is_kept(
        self, dtype: type[np.floating], target: Box2DFormat
    ) -> None:
        boxes = XYXY_BOXES.astype(dtype)
        assert Box2dConverter.convert(boxes, Box2DFormat.XYXY, target).dtype == dtype
        assert (
            Box2dConverter.convert_format(boxes, Box2DFormat.XYXY, target).dtype
            == dtype
        )

    @pytest.mark.parametrize("shape", [(4,), (0, 4), (2, 3, 4), (1, 1, 2, 4)])
    @pytest.mark.parametrize("target", list(Box2DFormat))
    def test_batch_shapes(self, shape: tuple[int, ...], target: Box2DFormat) -> None:
        boxes = np.broadcast_to(XYXY_BOXES[0], shape).copy()
        converted = Box2dConverter.convert(boxes, Box2DFormat.XYXY, target)
        assert converted.shape == shape
        np.testing.assert_allclose(
            converted.reshape(-1, 4),
            np.broadcast_to(
                EXPECTED[target.standardize_format()][0], (converted.size // 4, 4)
            ),
            rtol=1e-15,
        )

    @pytest.mark.parametrize("shape", [(), (3,), (2, 5)])
    def test_last_dimension_must_be_four(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match=r"shape \(\.\.\., 4\)"):
            Box2dConverter.convert(np.zeros(shape), Box2DFormat.XYXY, Box2DFormat.XYWH)


class TestDegenerateBoxes:
    """Aspect-ratio formats follow IEEE arithmetic for zero extents."""

    def test_zero_height_gives_infinite_or_undefined_aspect_ratio(self) -> None:
        boxes = np.array([[0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        with pytest.warns(RuntimeWarning):
            uvah = Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.UVAH)
        assert uvah[0, 2] == np.inf
        assert np.isnan(uvah[1, 2])
        np.testing.assert_array_equal(uvah[:, 3], [0.0, 0.0])

    def test_uvah_zero_height_round_trips_to_nan_width(self) -> None:
        uvah = np.array([[2.0, 0.0, np.inf, 0.0]])
        with np.errstate(invalid="ignore"):
            xyxy = Box2dConverter.convert(uvah, Box2DFormat.UVAH, Box2DFormat.XYXY)
        assert np.isnan(xyxy[0, 0])
        np.testing.assert_array_equal(xyxy[0, [1, 3]], [0.0, 0.0])

    def test_uvah_zero_width_round_trips(self) -> None:
        boxes = np.array([[2.0, 1.0, 2.0, 5.0]])
        uvah = Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.UVAH)
        np.testing.assert_array_equal(
            Box2dConverter.convert(uvah, Box2DFormat.UVAH, Box2DFormat.XYXY), boxes
        )

    def test_uvsr_zero_width_loses_height(self) -> None:
        uvsr = np.array([[2.0, 3.0, 0.0, 0.0]])
        with np.errstate(invalid="ignore"):
            xywh = Box2dConverter.convert(uvsr, Box2DFormat.UVSR, Box2DFormat.XYWH)
        assert xywh[0, 2] == 0.0
        assert np.isnan(xywh[0, 3])
