# utils

## Overview

Formulas, format conversion and metrics shared by the box classes, on plain arrays.

## Components

| Component | Description |
|-----------|-------------|
| [box2d_calculator.py](./box2d_calculator.py) | `BboxCalculator`, vectorized metrics such as IoU on XYXY arrays. |
| [box2d_converter.py](./box2d_converter.py) | `Box2dConverter`, direct conversion between every pair of formats on any `BoxArray`. |
| [box_geometry.py](./box_geometry.py) | `BoxGeometry`, the formula of every quantity in every format. |
| [box_array.py](./box_array.py) | `BoxArray`, the protocol NumPy arrays and torch tensors satisfy. |
| [coordinate.py](./coordinate.py) | `Coordinate`, the protocol of one column of boxes or one number. |
| [box_mask.py](./box_mask.py) | `BoxMask`, the protocol of comparison results. |
| [array_mask.py](./array_mask.py) | `ArrayMask`, the protocol of comparison results of arrays. |
| [box_index.py](./box_index.py) | `BoxIndex`, what selects boxes of a batch. |
| [selectable.py](./selectable.py) | `Selectable`, the protocol of arrays indexed by `BoxIndex`. |
| [array_namespace.py](./array_namespace.py) | `ArrayNamespace`, the module functions shared by array libraries. |
