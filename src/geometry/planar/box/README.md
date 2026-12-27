# box

## Overview

Axis-aligned 2D bounding boxes in absolute pixel coordinates (x right, y down). `Boxes2D` holds a batch, as a NumPy array or a tensor on any device, together with its `Box2DFormat`; `Box2D` holds one box on the host. Edges, sizes, areas, centers and conversions are computed from the held format by one set of formulas, on the array's own device.

## Components

| Component | Description |
|-----------|-------------|
| [box.py](./box.py) | `Box2D`, a single box with `value` of shape `(4,)`. |
| [boxes.py](./boxes.py) | `Boxes2D`, a batch with `value` of shape `(N, 4)` or `(..., N, 4)`. |
| [crop_slice.py](./crop_slice.py) | `CropSlice`, the row and column slices that crop a box out of an image. |
| [format.py](./format.py) | `Box2DFormat` enum and its aliases. |
| [utils/](./utils/README.md) | Formulas, conversion and IoU metrics on plain arrays. |

## Examples

```python
import numpy as np
from geometry.planar.box import Box2DFormat, Boxes2D

# validated() rejects empty and non-finite boxes; construction itself only checks the shape.
boxes = Boxes2D(
    np.array([[20.0, 30.0, 20.0, 20.0], [60.0, 70.0, 20.0, 20.0]]), Box2DFormat.CXCYWH
).validated()
corners = boxes.to_format(Box2DFormat.XYXY)
overlaps = boxes.iou(boxes)

# The same on a device, without waiting for it. (B, K, 4) holds K boxes per image.
candidates = Boxes2D(tensor_boxes, Box2DFormat.CXCYWH).clipped(width=640, height=480)
is_valid = candidates.is_valid()
kept = candidates[is_valid]
```
