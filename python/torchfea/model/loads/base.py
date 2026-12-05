from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from ..obj_base import BaseObj

if TYPE_CHECKING:
    from ..assembly import Assembly


class BaseLoad(BaseObj):
    """
    Define how a load contributes external potential, force and tangent.

    Attributes:
        _index: Native load index after registration, or None for an unbound load.
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "_indices_matrix",
        "_indices_force",
        "_index_matrix_coalesce",
        "_continuation_factor",
    ]

    _index: int | None

    def __init__(self) -> None:
        """Initialize Base Load with the supplied configuration."""
        super().__init__()
        self._indices_matrix: torch.Tensor = torch.zeros([2, 0], dtype=torch.int)
        """
            the coo index of the stiffness matricx of structural stress
        """

        self._indices_force: torch.Tensor
        """
            the coo index of the tructural stress
        """

        self._index_matrix_coalesce: torch.Tensor = torch.zeros([0], dtype=torch.int)
        """
            the start index of the stiffness matricx of structural stress
        """

        self._parameters: torch.Tensor = torch.zeros(0, dtype=torch.float64)
        """The parameters of this object.
        This is a 1D tensor containing all the parameters of this object.
        """

    @property
    def _parameters(self) -> torch.Tensor:
        """
        Collect the parameters used by the native integration kernel.

        Returns:
            Parameter values in the order expected by the native kernel.
        """
        if getattr(self, "_index", None) is not None:
            return self._assembly._load_values(self._index)
        return self._parameter_storage

    @_parameters.setter
    def _parameters(self, values: torch.Tensor) -> None:
        """
        Collect the parameters used by the native integration kernel.

        Args:
            values: Values in the order required by the receiving object.
        """
        if getattr(self, "_index", None) is not None:
            self._assembly._set_load_values(self._index, values)
        else:
            self._parameter_storage = values

    def _serialize(self) -> tuple[dict[str, Any], str]:
        """
        Collect persistent fields and class information for the model archive.

        Returns:
            Serialized values and type information used for reconstruction.
        """
        fields: dict[str, Any]
        name: str
        fields, name = super()._serialize()
        fields.pop("_parameter_storage", None)
        fields.pop("_index", None)
        fields["_parameters"] = self._serialize_obj(self._parameters)
        return fields, name

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)

    def get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Public load response entry point.

        Derived loads implement :meth:`_get_stiffness`; this method is kept as
        a stable wrapper so load strategies can decorate force and tangent
        responses without changing every assembly call site.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Force indices and entries, followed by tangent indices and entries when
            requested.
        """
        return self._get_stiffness(*args, RGC=RGC, if_onlyforce=if_onlyforce, **kwargs)

    def _get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Assemble the load force and its optional displacement tangent.

        Args:
            RGC: Per-object redundant coordinate fields.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Force indices and values, followed by tangent indices and values when requested.
        """
        raise NotImplementedError("_get_stiffness method not implemented")

    def get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Public potential-energy entry point for load strategies.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            External load potential at the supplied configuration.
        """
        return self._get_potential_energy(RGC=RGC)

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Get the potential energy for the load.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            External load potential at the supplied state.
        """
        raise NotImplementedError("get_potential_energy method not implemented")

    @staticmethod
    def get_F0() -> torch.Tensor:
        """
        Compute the force produced by the undeformed load configuration.

        Returns:
            Reference force vector.
        """
        raise NotImplementedError("get_F0 method not implemented")


class ContinuousLoad(BaseLoad):
    """
    Load wrapper with a scalar continuation factor.

    The factor multiplies the load residual, tangent and potential energy at
    the common public wrapper layer.  This keeps the underlying load
    implementation unchanged and makes rollback a solver-level operation:
    restore the last accepted configuration and factor, then retry.

    Attributes:
        _continuation_factor: Scale applied to the prescribed load at the current
            increment.
    """

    def __init__(self) -> None:
        """Initialize Continuous Load with the supplied configuration."""
        super().__init__()
        self._continuation_factor: float | torch.Tensor = 1.0

    @property
    def continuation_factor(self) -> float | torch.Tensor:
        """
        Current continuation factor; one means the full load.

        Returns:
            Continuation factor.
        """
        return self._continuation_factor

    @continuation_factor.setter
    def continuation_factor(self, value: float | torch.Tensor) -> None:
        """
        Continuation factor.

        Args:
            value: New value to assign.
        """
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError("continuation_factor must be a scalar")
            self._continuation_factor = value
        else:
            self._continuation_factor = float(value)

    def get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Return stiffness.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Force indices and entries, followed by tangent indices and entries when
            requested.
        """
        response: tuple[torch.Tensor, ...] = super().get_stiffness(
            *args, RGC=RGC, if_onlyforce=if_onlyforce, **kwargs
        )
        if if_onlyforce:
            force_indices: torch.Tensor
            force_values: torch.Tensor
            force_indices, force_values = response
            factor: torch.Tensor = self._factor_like(force_values)
            return force_indices, force_values * factor

        K_indices: torch.Tensor
        K_values: torch.Tensor
        force_indices, force_values, K_indices, K_values = response
        factor = self._factor_like(force_values)
        return (
            force_indices,
            force_values * factor,
            K_indices,
            K_values * factor,
        )

    def get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Compute the load potential for the supplied redundant coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Load potential for the supplied redundant coordinates.
        """
        energy: torch.Tensor = super().get_potential_energy(RGC=RGC)
        return energy * self._factor_like(energy)

    def _factor_like(self, reference: torch.Tensor) -> torch.Tensor:
        """
        Create a continuation factor with the dtype and device of the reference tensor.

        Args:
            reference: Reference value used to select the tensor dtype and device.

        Returns:
            Continuation factor with the dtype and device of the reference tensor.
        """
        if isinstance(self.continuation_factor, torch.Tensor):
            return self.continuation_factor.to(
                device=reference.device,
                dtype=reference.dtype,
            )
        return reference.new_tensor(self.continuation_factor)


# Both names are useful in user code; keep one implementation.
ContinuationLoad = ContinuousLoad
