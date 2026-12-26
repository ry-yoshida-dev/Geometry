"""Tests for Box2dConverter.convert on torch tensors; skipped when torch is not installed."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from geometry.planar import Box2dConverter, Box2DFormat

torch = pytest.importorskip("torch")

XYXY_BOXES: np.ndarray = np.array(
    [[3.0, 4.0, 13.0, 24.0], [0.5, 1.25, 5.0, 2.0], [100.0, 50.0, 107.0, 53.0]]
)
ALL_PAIRS: list[tuple[Box2DFormat, Box2DFormat]] = list(
    itertools.product(list(Box2DFormat), list(Box2DFormat))
)


def devices() -> list[str]:
    available = ["cpu"]
    if torch.cuda.is_available():
        available.append("cuda")
    if torch.backends.mps.is_available():
        available.append("mps")
    return available


@pytest.mark.parametrize(("source", "target"), ALL_PAIRS)
def test_matches_numpy(source: Box2DFormat, target: Box2DFormat) -> None:
    boxes = Box2dConverter.convert(XYXY_BOXES, Box2DFormat.XYXY, source)
    expected = Box2dConverter.convert(boxes, source, target)
    converted = Box2dConverter.convert(torch.from_numpy(boxes), source, target)
    np.testing.assert_allclose(converted.numpy(), expected, rtol=1e-15)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("target", list(Box2DFormat))
def test_device_and_dtype_are_kept(
    device: str, dtype_name: str, target: Box2DFormat
) -> None:
    dtype = getattr(torch, dtype_name)
    if device == "mps" and dtype_name == "float64":
        pytest.skip("MPS has no float64")
    boxes = torch.tensor(XYXY_BOXES, dtype=dtype, device=device)
    converted = Box2dConverter.convert(boxes, Box2DFormat.XYXY, target)
    assert converted.dtype == dtype
    assert converted.device == boxes.device
    expected = Box2dConverter.convert(
        XYXY_BOXES.astype(np.float32), Box2DFormat.XYXY, target
    )
    np.testing.assert_allclose(
        converted.float().cpu().numpy(), expected, rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("shape", [(4,), (0, 4), (2, 5, 4)])
def test_batch_shapes(shape: tuple[int, ...]) -> None:
    boxes = torch.rand(*shape, dtype=torch.float64) + torch.tensor(
        [0.0, 0.0, 2.0, 2.0], dtype=torch.float64
    )
    converted = Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.CXCYWH)
    assert tuple(converted.shape) == shape
    np.testing.assert_allclose(
        converted.numpy(),
        Box2dConverter.convert(boxes.numpy(), Box2DFormat.XYXY, Box2DFormat.CXCYWH),
        rtol=1e-15,
    )


def test_same_format_returns_input() -> None:
    boxes = torch.rand(2, 5, 4)
    assert Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.TLBR) is boxes


def test_integer_input_is_promoted_to_default_float() -> None:
    boxes = torch.tensor([[0, 0, 3, 3]])
    converted = Box2dConverter.convert(boxes, Box2DFormat.XYXY, Box2DFormat.UVWH)
    assert converted.dtype == torch.get_default_dtype()
    np.testing.assert_array_equal(converted.numpy(), [[1.5, 1.5, 3.0, 3.0]])


@pytest.mark.parametrize("target", list(Box2DFormat))
def test_gradients_flow(target: Box2DFormat) -> None:
    boxes = torch.tensor(XYXY_BOXES, requires_grad=True)
    Box2dConverter.convert(boxes, Box2DFormat.XYXY, target).sum().backward()
    assert boxes.grad is not None
    assert bool(torch.isfinite(boxes.grad).all())


def test_last_dimension_must_be_four() -> None:
    with pytest.raises(ValueError, match="shape"):
        Box2dConverter.convert(torch.zeros(3, 5), Box2DFormat.XYXY, Box2DFormat.XYWH)
