# box

## Overview

Axis-aligned 2D bounding boxes in image pixel coordinates (x right, y down). `Box2D` (shape `(4,)`) and `Boxes2D` (shape `(N, 4)`) hold boxes in every `Box2DFormat` as given, with no conversion; geometry such as edges, size, area, IoU, and crop slices is computed from the held format. `Box2dConverter.convert` converts between every pair of formats on NumPy arrays and torch tensors alike, keeping the device and dtype, for any leading batch shape `(..., 4)`.

## Components

| Component | Description |
|-----------|-------------|
| [base.py](./base.py) | Abstract `Box2D` over `float` or `np.ndarray`. |
| [box.py](./box.py) | Single box — `value` shape `(4,)`. |
| [boxes.py](./boxes.py) | Batch — `value` shape `(N, 4)`. |
| [format.py](./format.py) | `Box2DFormat` enum and its aliases. |
| [xyxy/](./xyxy/README.md) | Corners (`Box2D_XYXY`, `Boxes2D_XYXY`). |
| [xywh/](./xywh/README.md) | Top-left and size (`Box2D_XYWH`, `Boxes2D_XYWH`). |
| [uvwh/](./uvwh/README.md) | Center and size (`Box2D_UVWH`, `Boxes2D_UVWH`). |
| [uvah/](./uvah/README.md) | Center, aspect ratio, and height (`Box2D_UVAH`, `Boxes2D_UVAH`). |
| [uvsr/](./uvsr/README.md) | Center, area, and aspect ratio (`Box2D_UVSR`, `Boxes2D_UVSR`). |
| [utils/](./utils/README.md) | `BboxCalculator`, `Box2dConverter`, `BoxArray`. |

## Examples

```python
import numpy as np
from geometry.planar.box import Box2dConverter, Box2DFormat, Boxes2D

boxes = Boxes2D.register(
    value=np.array([[20.0, 30.0, 20.0, 20.0], [60.0, 70.0, 20.0, 20.0]]),
    box2d_format=Box2DFormat.CXCYWH,
)
boxes.box_format  # Box2DFormat.UVWH, the canonical member
corners = boxes.to_format(Box2DFormat.XYXY)
overlaps = boxes.iou(boxes)

# Device tensors of any leading shape, e.g. (B, K, 4) on the GPU, convert in place of the host:
xyxy = Box2dConverter.convert(tensor_boxes, Box2DFormat.CXCYWH, Box2DFormat.XYXY)
```
