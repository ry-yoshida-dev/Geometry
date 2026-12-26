# utils

## Overview

Box format conversion and metrics shared by the box classes.

## Components

| Component | Description |
|-----------|-------------|
| [box2d_calculator.py](./box2d_calculator.py) | `BboxCalculator`, vectorized metrics such as IoU on XYXY arrays. |
| [box2d_converter.py](./box2d_converter.py) | `Box2dConverter`, direct conversion between every pair of formats on any `BoxArray`. |
| [box_array.py](./box_array.py) | `BoxArray`, the protocol NumPy arrays and torch tensors satisfy for conversion. |
