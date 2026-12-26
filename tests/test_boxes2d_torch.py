"""Tests for Boxes2D holding torch tensors; skipped when torch is not installed."""

from __future__ import annotations

import numpy as np
import pytest

from geometry.planar import Box2dConverter, Box2DFormat, Boxes2D

torch = pytest.importorskip("torch")

XYXY_BOXES: np.ndarray = np.array(
    [[3.0, 4.0, 13.0, 24.0], [0.5, 1.25, 5.0, 2.0], [100.0, 50.0, 107.0, 53.0]]
)
CANONICAL_FORMATS: list[Box2DFormat] = [
    Box2DFormat.XYXY,
    Box2DFormat.XYWH,
    Box2DFormat.UVWH,
    Box2DFormat.UVAH,
    Box2DFormat.UVSR,
]
QUANTITIES: tuple[str, ...] = (
    "x1",
    "y1",
    "x2",
    "y2",
    "y_max",
    "width",
    "height",
    "area",
    "center",
    "aspect_ratio",
)


@pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
def test_matches_numpy(box_format: Box2DFormat) -> None:
    value = Box2dConverter.convert(XYXY_BOXES, Box2DFormat.XYXY, box_format)
    host = Boxes2D(value, box_format)
    device = Boxes2D(torch.from_numpy(value), box_format)
    for name in QUANTITIES:
        result = getattr(device, name)
        assert isinstance(result, torch.Tensor)
        np.testing.assert_allclose(result.numpy(), getattr(host, name), rtol=1e-15)
    np.testing.assert_allclose(
        device.clipped(105.0, 52.0).value.numpy(),
        host.clipped(105.0, 52.0).value,
        rtol=1e-15,
    )
    assert device.validated() is device


@pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
def test_nothing_but_validated_reads_values(box_format: Box2DFormat) -> None:
    """Meta tensors hold no data, so anything that would wait for a device raises on them."""
    boxes = Boxes2D(torch.zeros((2, 5, 4), device="meta"), box_format)
    for name in QUANTITIES:
        assert getattr(boxes, name).device.type == "meta"
    assert boxes.is_valid().shape == (2, 5)
    assert boxes.with_format(Box2DFormat.TLBR).value.shape == (2, 5, 4)
    limits = torch.zeros((2, 1), device="meta")
    assert boxes.clipped(limits, limits).value.shape == (2, 5, 4)
    assert boxes[1:].value.shape == (1, 5, 4)
    joined = Boxes2D.concatenate([boxes, boxes.with_format(Box2DFormat.UVWH)])
    assert joined.value.shape == (4, 5, 4)
    with pytest.raises((RuntimeError, NotImplementedError)):
        boxes.validated()


def test_selection_by_tensors() -> None:
    value = torch.from_numpy(XYXY_BOXES)
    boxes = Boxes2D(torch.stack([value, value + 1.0]), Box2DFormat.XYXY)
    images, rows = torch.tensor([0, 1]), torch.tensor([2, 0])
    assert torch.equal(boxes[images, rows].value, boxes.value[images, rows])
    assert torch.equal(boxes[boxes.is_valid()].value, boxes.value.reshape(-1, 4))


def test_validated_rejects_invalid_boxes() -> None:
    value = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, float("nan"), 1.0]])
    boxes = Boxes2D(value, Box2DFormat.XYXY)
    assert boxes.is_valid().tolist() == [True, False]
    with pytest.raises(ValueError, match="finite"):
        boxes.validated()


def test_single_box_of_a_tensor_raises() -> None:
    boxes = Boxes2D(torch.from_numpy(XYXY_BOXES), Box2DFormat.XYXY)
    with pytest.raises(TypeError, match="NumPy"):
        boxes[0]


@pytest.mark.parametrize("box_format", CANONICAL_FORMATS)
def test_gradients_flow_through_clipping(box_format: Box2DFormat) -> None:
    value = torch.from_numpy(
        Box2dConverter.convert(XYXY_BOXES, Box2DFormat.XYXY, box_format)
    ).requires_grad_()
    clipped = Boxes2D(value, box_format).clipped(200.0, 200.0)
    (clipped.area.sum() + clipped.center.sum()).backward()
    assert value.grad is not None
    assert bool(torch.isfinite(value.grad).all())


def test_tensor_subclass_uses_torch() -> None:
    class Tagged(torch.Tensor):  # type: ignore[name-defined, misc]
        """Tensor subclass defined outside torch."""

    boxes = Boxes2D(torch.from_numpy(XYXY_BOXES).as_subclass(Tagged), Box2DFormat.XYXY)
    assert len(Boxes2D.concatenate([boxes, boxes])) == 6
