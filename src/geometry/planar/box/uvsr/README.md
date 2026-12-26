# uvsr

## Overview

Concrete UVSR bounding boxes: center, area, and aspect ratio `u, v, s, r` with `s = width * height` and `r = width / height`; requires positive `s` and `r`. Width is `sqrt(s * r)` and height `sqrt(s / r)`; area and aspect ratio are read directly. Prefer `Box2D.register` / `Boxes2D.register` with `Box2DFormat.UVSR` (or its alias) over constructing these classes directly.

## Components

| Component | Description |
|-----------|-------------|
| [box.py](./box.py) | `Box2D_UVSR` — single box, `value` shape `(4,)`. |
| [boxes.py](./boxes.py) | `Boxes2D_UVSR` — batch, `value` shape `(N, 4)`. |
