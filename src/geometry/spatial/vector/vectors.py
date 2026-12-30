from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import NumericArray
from units import Angle, AngleUnit

from .vector import Vector3D


@dataclass
class Vectors3D:
    """
    A batch of 3D vectors stored as an (N, 3) array.
    """

    value: NumericArray

    def __post_init__(self) -> None:
        if self.value.ndim != 2:
            raise ValueError(
                f"value must have shape (n, 3), got shape {self.value.shape}"
            )
        if self.value.shape[1] != 3:
            raise ValueError(
                f"value must have shape (n, 3), got shape {self.value.shape}"
            )

    @property
    def x(self) -> NumericArray:
        """
        Get the X components.

        Returns
        -------
        NumericArray
            The X components, with shape (N,).
        """
        return self.value[:, 0]

    @property
    def y(self) -> NumericArray:
        """
        Get the Y components.

        Returns
        -------
        NumericArray
            The Y components, with shape (N,).
        """
        return self.value[:, 1]

    @property
    def z(self) -> NumericArray:
        """
        Get the Z components.

        Returns
        -------
        NumericArray
            The Z components, with shape (N,).
        """
        return self.value[:, 2]

    @property
    def unit_vectors(self) -> NumericArray:
        """
        Return the unit vectors of the vectors.

        Returns
        -------
        NumericArray:
            The unit vectors of the vectors in the form of (n, 3).
        """
        norm = np.linalg.norm(self.value, axis=-1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError("Cannot compute a unit vector from a zero-length vector.")
        return cast(NumericArray, self.value / norm)

    def to_azimuthal_angles(self, up_index: int) -> Angle:
        """
        Measure the angle between each vector and the up axis.

        Parameters
        ----------
        up_index: int
            The index of the up axis.

        Returns
        -------
        Angle:
            The angles in [0, pi] radians: 0 along the up axis, pi / 2 across it.
        """
        if up_index not in [0, 1, 2]:
            raise ValueError(f"Invalid up index: {up_index}")
        # Multiplying by 1.0 keeps small integers from giving half-precision results.
        up, first, second = (
            self.value[:, index] * 1.0
            for index in (up_index, up_index - 1, up_index - 2)
        )
        across = np.hypot(first, second)
        if np.any((across == 0) & (up == 0)):
            raise ValueError("Cannot compute a unit vector from a zero-length vector.")
        # The arccosine of the normalized up component loses small angles, whose cosine rounds to one.
        azimuthal_angles = np.arctan2(across, up)
        return Angle(value=azimuthal_angles, unit=AngleUnit.RADIAN)

    def to_polar_angles(self, forward_index: int, right_index: int) -> Angle:
        """
        Measure the heading of each vector in the plane of the forward and right axes.

        Parameters
        ----------
        forward_index: int
            The index of the forward axis.
        right_index: int
            The index of the right axis.

        Returns
        -------
        Angle:
            The angles in [-pi, pi] radians: 0 along the forward axis, pi / 2 along the right axis.
        """
        if forward_index not in [0, 1, 2]:
            raise ValueError(f"Invalid forward index: {forward_index}")
        if right_index not in [0, 1, 2]:
            raise ValueError(f"Invalid right index: {right_index}")
        if forward_index == right_index:
            raise ValueError("Forward index and right index must be different")
        if not np.all(np.any(self.value, axis=1)):
            raise ValueError("Cannot compute a unit vector from a zero-length vector.")
        # Multiplying by 1.0 keeps small integers from giving half-precision results.
        polar_angles = np.arctan2(
            self.value[:, right_index] * 1.0, self.value[:, forward_index] * 1.0
        )
        return Angle(value=polar_angles, unit=AngleUnit.RADIAN)

    def __len__(self) -> int:
        """
        Return the number of vectors.

        Returns
        -------
        int:
            The number of vectors.
        """
        return len(self.value)

    def __getitem__(self, index: int) -> Vector3D:
        """
        Return the vector at the given index.

        Returns
        -------
        Vector3D:
            The vector at the given index.
        """
        return Vector3D(value=self.value[index])

    def __iter__(self) -> Iterator[Vector3D]:
        for value in self.value:
            yield Vector3D(value=value)

    def __str__(self) -> str:
        return f"Vectors3D(n={len(self)}, shape={self.value.shape})"
