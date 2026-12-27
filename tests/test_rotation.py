"""Tests for GeometryRotationMatrix composition."""

from __future__ import annotations

import numpy as np
import pytest
from cartesian_axis import CoordinateHandedness
from handedness_rotation import IntrinsicRotationOrder, SingleHandedRotation
from rotation import RotationMatrix
from scipy.spatial.transform import Rotation

from geometry.utils.rotation import GeometryRotationMatrix

X_RADIAN: float = 0.3
Y_RADIAN: float = -0.7
Z_RADIAN: float = 1.1


class TestGeometryRotationMatrix:
    """Composite rotations must follow the intrinsic convention."""

    def test_returns_rotation_matrix(self) -> None:
        matrix = GeometryRotationMatrix.from_xyz_angles(X_RADIAN, Y_RADIAN, Z_RADIAN)
        assert isinstance(matrix, SingleHandedRotation)
        assert isinstance(matrix.rotation, RotationMatrix)
        assert matrix.is_right_handed

    @pytest.mark.parametrize("order", list(IntrinsicRotationOrder))
    def test_matches_scipy_intrinsic_euler(self, order: IntrinsicRotationOrder) -> None:
        angles: dict[str, float] = {"X": X_RADIAN, "Y": Y_RADIAN, "Z": Z_RADIAN}
        matrix = GeometryRotationMatrix.from_xyz_angles(
            X_RADIAN, Y_RADIAN, Z_RADIAN, order=order
        )
        expected = Rotation.from_euler(
            order.value, [angles[axis] for axis in order.value]
        ).as_matrix()
        np.testing.assert_allclose(matrix.rotation_matrix, expected, atol=1e-12)

    @pytest.mark.parametrize("handedness", list(CoordinateHandedness))
    def test_each_axis_reads_back_its_angle(
        self, handedness: CoordinateHandedness
    ) -> None:
        rotations = [
            GeometryRotationMatrix.register_from_x_radian(X_RADIAN, handedness),
            GeometryRotationMatrix.register_from_y_radian(Y_RADIAN, handedness),
            GeometryRotationMatrix.register_from_z_radian(Z_RADIAN, handedness),
        ]
        assert all(
            rotation.coordinate_handedness is handedness for rotation in rotations
        )
        np.testing.assert_allclose(
            [rotation.rotation_vector for rotation in rotations],
            np.diag([X_RADIAN, Y_RADIAN, Z_RADIAN]),
            atol=1e-12,
        )

    @pytest.mark.parametrize("order", list(IntrinsicRotationOrder))
    def test_matrix_does_not_depend_on_handedness(
        self, order: IntrinsicRotationOrder
    ) -> None:
        left, right = (
            GeometryRotationMatrix.from_xyz_angles(
                X_RADIAN,
                Y_RADIAN,
                Z_RADIAN,
                order=order,
                coordinate_system=handedness,
            )
            for handedness in (CoordinateHandedness.LEFT, CoordinateHandedness.RIGHT)
        )
        assert left.is_left_handed
        np.testing.assert_array_equal(left.rotation_matrix, right.rotation_matrix)
