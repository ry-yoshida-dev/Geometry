# uvah

## Overview

Concrete UVAH bounding boxes: center, aspect ratio, and height `u, v, a, h` with `a = width / height`; requires positive `a` and `h`, so zero-height boxes cannot be held. Width is `a * h`; the aspect ratio is read directly. Prefer `Box2D.register` / `Boxes2D.register` with `Box2DFormat.UVAH` (or its alias) over constructing these classes directly.

## Components

| Component | Description |
|-----------|-------------|
| [box.py](./box.py) | `Box2D_UVAH` — single box, `value` shape `(4,)`. |
| [boxes.py](./boxes.py) | `Boxes2D_UVAH` — batch, `value` shape `(N, 4)`. |
