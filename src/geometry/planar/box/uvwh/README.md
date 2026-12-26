# uvwh

## Overview

Concrete UVWH bounding boxes: center plus size `u, v, width, height`; requires positive width and height. Prefer `Box2D.register` / `Boxes2D.register` with `Box2DFormat.UVWH` (or its alias) over constructing these classes directly.

## Components

| Component | Description |
|-----------|-------------|
| [box.py](./box.py) | `Box2D_UVWH` — single box, `value` shape `(4,)`. |
| [boxes.py](./boxes.py) | `Boxes2D_UVWH` — batch, `value` shape `(N, 4)`. |
