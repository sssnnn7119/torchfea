from __future__ import annotations

from typing import Any, ClassVar

import torch

from torchfea import _capi

from ..obj_base import BaseObj


class BaseLoad(BaseObj):
    """
    Define how a load contributes external potential, force and tangent.

    """

    @property
    def _parameter_storage(self) -> torch.Tensor:
        """Return the native parameter_storage value.

        Returns:
            Parameter storage.
        """
        return _capi.base_load_get_parameter_storage(self._definition_fields)

    @_parameter_storage.setter
    def _parameter_storage(self, value: torch.Tensor) -> None:
        """Update the native parameter_storage value.

        Args:
            value: Parameter storage.
        """
        _capi.base_load_set_parameter_storage(self._definition_fields, value)

    @property
    def _indices_force(self) -> torch.Tensor:
        """Return the native indices_force value.

        Returns:
            Indices force.
        """
        return _capi.base_load_get_indices_force(self._definition_fields)

    @_indices_force.setter
    def _indices_force(self, value: torch.Tensor) -> None:
        """Update the native indices_force value.

        Args:
            value: Indices force.
        """
        _capi.base_load_set_indices_force(self._definition_fields, value)

    @property
    def _indices_matrix(self) -> torch.Tensor:
        """Return the native indices_matrix value.

        Returns:
            Indices matrix.
        """
        return _capi.base_load_get_indices_matrix(self._definition_fields)

    @_indices_matrix.setter
    def _indices_matrix(self, value: torch.Tensor) -> None:
        """Update the native indices_matrix value.

        Args:
            value: Indices matrix.
        """
        _capi.base_load_set_indices_matrix(self._definition_fields, value)

    @property
    def _index_matrix_coalesce(self) -> torch.Tensor:
        """Return the native index_matrix_coalesce value.

        Returns:
            Index matrix coalesce.
        """
        return _capi.base_load_get_index_matrix_coalesce(self._definition_fields)

    @_index_matrix_coalesce.setter
    def _index_matrix_coalesce(self, value: torch.Tensor) -> None:
        """Update the native index_matrix_coalesce value.

        Args:
            value: Index matrix coalesce.
        """
        _capi.base_load_set_index_matrix_coalesce(self._definition_fields, value)

    _uses_native_response: ClassVar[bool] = False
    """Whether the concrete load delegates its response hooks to the C++ kernel."""

    def __init__(self) -> None:
        """Initialize Base Load with the supplied configuration."""
        _capi.base_load_init(self._definition_fields)

    @property
    def _parameters(self) -> torch.Tensor:
        """
        Collect the parameters used by the native integration kernel.

        Returns:
            Parameter values in the order expected by the native kernel.
        """
        return self._parameter_storage

    @_parameters.setter
    def _parameters(self, values: torch.Tensor) -> None:
        """
        Collect the parameters used by the native integration kernel.

        Args:
            values: Values in the order required by the receiving object.
        """
        self._parameter_storage = values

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
        if not self._uses_native_response:
            raise NotImplementedError("_get_stiffness method not implemented")
        return tuple(
            _capi.load_definition_response(
                self._definition_fields,
                self._assembly._definition,
                RGC,
                1 if if_onlyforce else 2,
            )
        )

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
        if not self._uses_native_response:
            raise NotImplementedError("get_potential_energy method not implemented")
        return _capi.load_definition_response(
            self._definition_fields, self._assembly._definition, RGC, 0
        )[0]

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

    @property
    def _continuation_factor(self) -> torch.Tensor | float | int:
        """Return the native continuation_factor value.

        Returns:
            Scale applied to the prescribed load at the current.
        """
        return _capi.continuous_load_get_continuation_factor(self._definition_fields)

    @_continuation_factor.setter
    def _continuation_factor(self, value: torch.Tensor | float) -> None:
        """Update the native continuation_factor value.

        Args:
            value: Scale applied to the prescribed load at the current.
        """
        _capi.continuous_load_set_continuation_factor(self._definition_fields, value)

    def __init__(self) -> None:
        """Initialize Continuous Load with the supplied configuration."""
        _capi.continuous_load_init(self._definition_fields)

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
        _capi.continuous_load_set_continuation_factor(self._definition_fields, value)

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
        return tuple(_capi.scale_load(response, self._definition_fields))

    def get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Compute the load potential for the supplied redundant coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Load potential for the supplied redundant coordinates.
        """
        energy: torch.Tensor = super().get_potential_energy(RGC=RGC)
        return _capi.scale_load([energy], self._definition_fields)[0]


# Both names are useful in user code; keep one implementation.
ContinuationLoad = ContinuousLoad
