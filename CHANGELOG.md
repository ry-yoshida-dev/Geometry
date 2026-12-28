# Changelog

## [Unreleased]

## [0.5.0] - 2026-12-28

### Added

- `CropSlice`, the type of `Box2D.crop_slice` and of the elements of `Boxes2D.crop_slice`, whose bounds are `int` instead of `Any`.

### Changed

- Indexing `Points2D`, `Vectors2D`, `Lines2D`, `Points3D` and `Lines3D` is typed by the index: an `int` gives the single object and a `slice` the batch, so callers no longer need `isinstance` or `cast`.

## [0.4.0] - 2026-12-28

### Changed

- **Breaking:** renamed classes whose names did not say what they do. Behavior is unchanged.

  | Before | After |
  |---|---|
  | `Geometry2DMeasure` (`planar/measure.py`) | `ShapeDistanceCalculator` (`planar/shape_distance_calculator.py`) |
  | `GeometryRotationMatrix` (`utils/rotation.py`) | `AxisRotationFactory` (`utils/axis_rotation_factory.py`) |
  | `NormalValue` (`spatial/normal/normal_value.py`) | `SurfaceNormal` (`spatial/normal/vector.py`) |
  | Abstract `Line2D`, `Point2D`, `Vector2D` in each `planar/*/base.py` | `Line2DBase`, `Point2DBase`, `Vector2DBase` |
  | Abstract `Line3D`, `Point3D`, `Vector3D` in each `spatial/*/base.py` | `Line3DBase`, `Point3DBase`, `Vector3DBase` |

  The concrete `Line2D`, `Point2D`, `Vector2D`, `Line3D`, `Point3D` and `Vector3D` keep their names.

## [0.3.1] - 2026-12-27

### Fixed

- `GeometryRotationMatrix` returned the inverse rotation for `CoordinateHandedness.LEFT`: `register_from_x_radian`, `register_from_y_radian`, `register_from_z_radian` and `from_xyz_angles` turned by the negative of the angle given. The matrix is now the same for either handedness, as `handedness_rotation` defines it. **Results for `LEFT` change direction;** code that negated its angles to make up for this must stop. Results for `RIGHT` are unchanged.

## [0.3.0] - 2026-12-27

### Added

- `Boxes2D` is generic over the array it holds, `Boxes2D[Float64Array]` or `Boxes2D[torch.Tensor]`, and returns that type from every quantity. Batches of shape `(..., N, 4)` are accepted.
- `Boxes2D.is_valid`, `validated`, `with_format`, `clipped` and `concatenate`, and selection by masks, integer arrays and tuples of them.
- Calling `Box2D(value, box_format)` or `Boxes2D(value, box_format)` directly. For `Boxes2D` this checks only the shape; `register` still rejects empty boxes.
- `Box2dConverter.centers`, for boxes of any array library.

### Changed

- **Breaking for type checkers:** the annotation `Boxes2D` needs its array type, such as `Boxes2D[FloatArray]`.
- `Box2dConverter.convert` promotes integer NumPy arrays to float64 before computing, like `convert_format`.

### Removed

- **Breaking:** the classes per format (`Box2D_XYXY`, `Boxes2D_XYXY` and those of XYWH, UVWH, UVAH and UVSR), their subpackages, and the abstract `planar.box.base.Box2D`. Use `Box2D` and `Boxes2D`, whose `box_format` tells the format.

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
