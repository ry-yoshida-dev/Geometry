# Changelog

## 0.2.1

### Fixed

- Importing `geometry` failed on Python 3.12, because `Box2dConverter` used `typing.TypeIs`, added in Python 3.13.

## 0.2.0

### Added

- `Box2D` and `Boxes2D` hold boxes in every `Box2DFormat`: new `Box2D_UVWH`, `Box2D_UVAH`, `Box2D_UVSR` and their batched `Boxes2D_*` classes. Aliases resolve to the canonical member.
- `Box2dConverter.convert`, converting between every pair of formats on any `BoxArray` (floating NumPy arrays, `torch.Tensor`, CuPy arrays) of shape `(..., 4)`, on the input's device and dtype. Torch is not a dependency.
- `BoxArray` protocol.
- `Box2D.iou` and `Boxes2D.iou`, for boxes of any format.

### Changed

- Each pair of formats uses its own direct formula instead of routing through XYWH, so results may differ from 0.1.0 in the last bit (e.g. UVWH to XYXY now computes `cx + w / 2` instead of `(cx - w / 2) + w`).
- Converting float16 or float32 boxes to UVAH or UVSR keeps their dtype; 0.1.0 returned float64.
- `Box2dConverter.convert_format` raises `ValueError` for inputs not of shape `(..., 4)`.

### Removed

- `Box2dConverters` (`planar/box/utils/converters.py`), never exported and no longer used, whose eps-clamped UVSR formula disagreed with the other conversions.
