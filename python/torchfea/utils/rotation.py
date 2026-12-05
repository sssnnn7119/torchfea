"""One active 3-D rotation with interchangeable representations.

Quaternions use scalar-first [w, x, y, z]. Euler angles use radians and the
XYZ convention R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Rotation vectors use
axis times angle in radians. The canonical quaternion has w >= 0, so the
reported rotation vector is the principal one (angle <= pi).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import torch

if TYPE_CHECKING:
    pass


RotationInput: TypeAlias = Sequence[float] | np.ndarray | torch.Tensor
MatrixInput: TypeAlias = Sequence[Sequence[float]] | np.ndarray | torch.Tensor


def skew_symmetric(vector: torch.Tensor) -> torch.Tensor:
    """
    Return the 3x3 matrix S such that S @ v = vector cross v.

    Args:
        vector: Cartesian components to transform.

    Returns:
        3x3 matrix S such that S @ v = vector cross v.
    """
    return torch.ops.torchfea.skew_symmetric(vector.cpu())


def _vector(value: RotationInput, length: int, name: str) -> torch.Tensor:
    """
    Vector.

    Args:
        value: Value to store or convert.
        length: Expected number of scalar components.
        name: Name used for registration or lookup.

    Returns:
        Vector.
    """
    tensor: torch.Tensor = torch.as_tensor(value, device="cpu")
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.get_default_dtype())
    if tensor.shape != (length,) or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain {length} finite numbers.")
    return tensor


class Rotation:
    """
    An active 3-D rotation stored as a normalized scalar-first quaternion.

    Construct with ``from_rotvec``, ``from_quaternion``, ``from_matrix``, or
    ``from_euler``. The corresponding ``as_*`` methods return tensors; angles
    are radians unless ``degrees=True`` is requested for Euler angles.

    Attributes:
        __slots__: Slots.
        _quaternion: Normalized quaternion in scalar-first order.
    """

    __slots__: tuple[str] = ("_quaternion",)

    def __init__(self, quaternion: torch.Tensor) -> None:
        """
        Initialize Rotation with the supplied configuration.

        Args:
            quaternion: Quaternion representing the rotation.
        """
        self._quaternion: torch.Tensor = torch.ops.torchfea.normalize_quaternion(
            quaternion.cpu()
        )

    @classmethod
    def from_quaternion(cls, quaternion: RotationInput) -> Rotation:
        """
        Create from scalar-first [w, x, y, z].

        Args:
            quaternion: Quaternion representing the rotation.

        Returns:
            From scalar-first [w, x, y, z].
        """
        return cls(_vector(quaternion, 4, "quaternion"))

    @classmethod
    def from_rotvec(cls, rotation_vector: RotationInput) -> Rotation:
        """
        Create from axis times angle, in radians.

        Args:
            rotation_vector: Axis-angle rotation vector in radians.

        Returns:
            From axis times angle, in radians.
        """
        return cls(
            torch.ops.torchfea.quaternion_from_rotvec(
                _vector(rotation_vector, 3, "rotation_vector")
            )
        )

    @classmethod
    def from_matrix(cls, matrix: MatrixInput) -> Rotation:
        """
        Create from a proper orthogonal 3x3 matrix.

        Args:
            matrix: Coefficient matrix of the linear system.

        Returns:
            From a proper orthogonal 3x3 matrix.
        """
        r: torch.Tensor = torch.as_tensor(matrix, device="cpu")
        if not r.is_floating_point():
            r = r.to(torch.get_default_dtype())
        return cls(torch.ops.torchfea.quaternion_from_matrix(r))

    @classmethod
    def from_euler(cls, angles: RotationInput, *, degrees: bool = False) -> Rotation:
        """
        Create from XYZ roll, pitch, yaw, with R = Rz @ Ry @ Rx.

        Args:
            angles: Euler angles in the specified axis sequence.
            degrees: Whether angular values are expressed in degrees.

        Returns:
            From XYZ roll, pitch, yaw, with R = Rz @ Ry @ Rx.
        """
        return cls(
            torch.ops.torchfea.quaternion_from_euler(
                _vector(angles, 3, "angles"), degrees
            )
        )

    def as_quaternion(self) -> torch.Tensor:
        """
        Return scalar-first [w, x, y, z].

        Returns:
            Scalar-first [w, x, y, z].
        """
        return self._quaternion.clone()

    def as_matrix(self) -> torch.Tensor:
        """
        Return the active 3x3 rotation matrix.

        Returns:
            Active 3x3 rotation matrix.
        """
        return torch.ops.torchfea.quaternion_as_matrix(self._quaternion)

    @staticmethod
    def matrix_derivatives(
        rotation_vector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return R, dR/dz, d²R/dz² for the supplied rotation vector z.

        Shapes are (3,3), (3,3,3), (3,3,3,3), with derivative axes last.
        The vectorized analytic formulas remain finite at zero rotation.

        Args:
            rotation_vector: Axis-angle rotation vector in radians.

        Returns:
            R, dR/dz, d²R/dz² for the supplied rotation vector z.
        """
        return torch.ops.torchfea.rotation_derivatives(rotation_vector.cpu())

    def as_rotvec(self) -> torch.Tensor:
        """
        Return the principal axis-angle rotation vector in radians.

        Returns:
            Principal axis-angle rotation vector in radians.
        """
        return torch.ops.torchfea.quaternion_as_rotvec(self._quaternion)

    def as_euler(self, *, degrees: bool = False) -> torch.Tensor:
        """
        Return XYZ roll, pitch, yaw; chooses roll=0 at gimbal lock.

        Args:
            degrees: Whether angular values are expressed in degrees.

        Returns:
            XYZ roll, pitch, yaw; chooses roll=0 at gimbal lock.
        """
        return torch.ops.torchfea.quaternion_as_euler(self._quaternion, degrees)

    def inverse(self) -> Rotation:
        """
        Return the inverse rotation.

        Returns:
            Inverse rotation.
        """
        return Rotation(self._quaternion * self._quaternion.new_tensor([1, -1, -1, -1]))

    def compose(self, other: Rotation) -> Rotation:
        """
        Return self @ other: apply other first, then self.

        Args:
            other: Object to compare with this instance.

        Returns:
            Self @ other: apply other first, then self.
        """
        if not isinstance(other, Rotation):
            raise TypeError("other must be a Rotation.")
        return Rotation(
            torch.ops.torchfea.quaternion_product(self._quaternion, other._quaternion)
        )

    def apply(self, vector: RotationInput | Sequence[Sequence[float]]) -> torch.Tensor:
        """
        Rotate a 3-vector or an array whose final dimension is 3.

        Args:
            vector: Cartesian components to transform.

        Returns:
            Apply.
        """
        value: torch.Tensor = torch.as_tensor(
            vector, device=self._quaternion.device, dtype=self._quaternion.dtype
        )
        if value.ndim == 0 or value.shape[-1] != 3:
            raise ValueError("vector must have a final dimension of length 3.")
        return value @ self.as_matrix().T
