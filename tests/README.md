# Tests

## Overview

Unit tests for the `geometry` package, one file per primitive or behavior.

## Components

| Component | Description |
| --- | --- |
| [test_box2d_conversion.py](test_box2d_conversion.py) | Tests for 2D box format conversion. |
| [test_box2d_converter_arrays.py](test_box2d_converter_arrays.py) | Tests for exact conversion formulas, dtypes, batch shapes, and degenerate boxes on NumPy arrays. |
| [test_box2d_converter_torch.py](test_box2d_converter_torch.py) | Tests for conversion on torch tensors; skipped without torch. |
| [test_box2d_crop_slice.py](test_box2d_crop_slice.py) | Tests for cropping and slicing with 2D boxes. |
| [test_box2d_formats_held.py](test_box2d_formats_held.py) | Tests for holding boxes in every format. |
| [test_box2d_scalars_and_formats.py](test_box2d_scalars_and_formats.py) | Tests for 2D box scalar accessors and formats. |
| [test_box_calculator.py](test_box_calculator.py) | Tests for IoU variants against measured areas, and for degenerate boxes. |
| [test_boxes2d_batches.py](test_boxes2d_batches.py) | Tests for validity, selection, clipping, concatenation, and typing of box batches. |
| [test_boxes2d_indexing.py](test_boxes2d_indexing.py) | Tests for indexing batched 2D boxes. |
| [test_boxes2d_torch.py](test_boxes2d_torch.py) | Tests for box batches held as torch tensors; skipped without torch. |
| [test_integer_coordinates.py](test_integer_coordinates.py) | Tests that integer coordinates do not wrap around. |
| [test_lines2d.py](test_lines2d.py) | Tests for 2D line segments. |
| [test_lines3d.py](test_lines3d.py) | Tests for 3D line segments. |
| [test_normal_map.py](test_normal_map.py) | Tests for surface normal maps. |
| [test_points2d.py](test_points2d.py) | Tests for 2D points. |
| [test_points2d_contains.py](test_points2d_contains.py) | Tests for 2D point containment checks. |
| [test_points3d.py](test_points3d.py) | Tests for 3D points. |
| [test_polar_coordinate.py](test_polar_coordinate.py) | Tests for polar coordinates. |
| [test_axis_rotation_factory.py](test_axis_rotation_factory.py) | Tests for rotation matrix helpers. |
| [test_vectors2d.py](test_vectors2d.py) | Tests for 2D vectors. |
| [test_vectors3d.py](test_vectors3d.py) | Tests for 3D vectors. |
