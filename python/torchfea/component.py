"""Common protocols for persistent inputs, working models and device caches."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import fields
from typing import NamedTuple, Self

import torch

from ._ffi import Handle, call

type Device = torch.device | str
type TensorLike = torch.Tensor | float | Sequence[float] | Sequence[Sequence[float]]


class ComponentParameters:
    """Independent CPU tensors. Cloning retains autograd, detached() starts a new graph."""

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                if isinstance(value, torch.Tensor):
                    dtype = value.dtype if value.is_floating_point() else torch.float64
                    tensor = value.to(device="cpu", dtype=dtype, copy=True)
                else:
                    tensor = torch.tensor(value, device="cpu", dtype=torch.float64)
                setattr(self, field.name, tensor)

    @classmethod
    def _from_native(cls, values) -> Self:
        """Adopt independent CPU tensors already copied by the native query."""
        result = cls.__new__(cls)
        for field, value in zip(fields(cls), values, strict=True):
            setattr(result, field.name, value)
        return result

    def clone(self) -> Self:
        return type(self)(*(getattr(self, f.name) for f in fields(self)))

    def detached(self) -> Self:
        result = self.clone()
        for f in fields(result):
            value = getattr(result, f.name)
            if value is not None:
                setattr(result, f.name, value.detach())
        return result

    def __deepcopy__(self, memo):
        return self.detached()


class EmptyParameters(ComponentParameters):
    """A component without continuous inputs."""


class ComponentDefinition:
    """Topology and initial data for a working component."""


class ForceContribution(NamedTuple):
    """Force entries before accumulation at shared coordinates."""

    indices: torch.Tensor
    values: torch.Tensor


class ForceAndTangent(NamedTuple):
    """Force entries and the consistent tangent in sparse COO format."""

    force: ForceContribution
    indices: torch.Tensor
    values: torch.Tensor


class EnergyProvider:
    """A component contributing energy, force and tangent to the assembly."""

    __slots__ = ()

    def get_potential_energy(self, displacement: torch.Tensor) -> torch.Tensor:
        """Use local displacements for elements and full RGC for instances and loads."""
        return call(
            f"{self._energy_type}_get_potential_energy", self._handle, displacement
        )

    def get_force(self, displacement: torch.Tensor) -> ForceContribution:
        """Return unassembled force entries in the input coordinate system."""
        return ForceContribution(
            *call(f"{self._energy_type}_get_force", self._handle, displacement)
        )

    def get_force_and_tangent(self, displacement: torch.Tensor) -> ForceAndTangent:
        """Evaluate force and tangent together for the same displacement."""
        rows, force, indices, values = call(
            f"{self._energy_type}_get_force_and_tangent", self._handle, displacement
        )
        return ForceAndTangent(ForceContribution(rows, force), indices, values)


class Component:
    """Working component created during assembly construction."""

    __slots__ = (
        "__weakref__",
        "_definition",
        "_handle",
        "_name",
        "_parent",
        "_readonly",
        "_shared_definition",
    )

    def __init__(
        self,
        handle: Handle,
        definition: ComponentDefinition,
        parent: Component | None,
        name: str,
    ):
        self._handle = handle
        self._definition = definition
        self._parent = parent
        self._name = name
        self._readonly = parent._readonly if parent is not None else False
        self._shared_definition = parent is not None and parent._shared_definition

    def _borrow(self, model: str, child: str, *args) -> Handle:
        """Propagate a read-only objective view to its child handles."""
        query = "get_const" if self._readonly else "get"
        return call(f"{model}_{query}_{child}", self._handle, *args)

    def get_parent(self) -> Component | None:
        return self._parent

    def get_definition(self) -> ComponentDefinition:
        """Copy shared callback metadata only when a caller requests it."""
        return (
            deepcopy(self._definition) if self._shared_definition else self._definition
        )

    @property
    def definition(self) -> ComponentDefinition:
        return self.get_definition()

    @property
    def device(self) -> torch.device:
        return self.get_device()

    def get_device(self) -> torch.device:
        """Public component views belong to the CPU model or a CPU objective."""
        self._handle.check(self._handle.kind)
        return torch.device("cpu")


class _ParameterizedComponent(Component):
    """A component with editable working inputs."""

    Parameters = EmptyParameters

    def get_parameters(self) -> ComponentParameters | None:
        return self.Parameters()

    def set_parameters(self, parameters: ComponentParameters) -> None:
        self._validate(parameters)

    def _require_writable(self):
        """Enforce the objective's read-only view throughout the assembly tree."""
        if self._readonly:
            raise TypeError("The objective's assembly is read-only")

    def _validate(self, parameters):
        self._require_writable()
        if not isinstance(parameters, self.Parameters):
            raise TypeError(f"Expected {self.Parameters.__name__}")

    @property
    def parameters(self) -> ComponentParameters | None:
        return self.get_parameters()

    @parameters.setter
    def parameters(self, value: ComponentParameters) -> None:
        self.set_parameters(value)


class _AssemblyMember(Component):
    """A named CPU model with a range assigned by its parent assembly."""

    __slots__ = ()
    _slice_query = "Assembly_get_rgc_slice"

    def get_num_rgc_dofs(self) -> int:
        """Return the width of the assigned full-coordinate block."""
        begin, end = self.get_rgc_slice()
        return end - begin

    def get_rgc_slice(self) -> tuple[int, int]:
        """Return the half-open range assigned during initialization."""
        return call(self._slice_query, self._parent._handle, self._name)


class _AssemblyComponent(_AssemblyMember, _ParameterizedComponent):
    """An assembly member with editable working inputs."""


def _add(entries, value, name, expected, *, prefix=None):
    if not isinstance(value, expected):
        raise TypeError(f"Expected {expected.__name__}")
    if name is None:
        prefix = prefix or type(value).__name__.removesuffix("Definition")
        i = 0
        while f"{prefix}_{i}" in entries:
            i += 1
        name = f"{prefix}_{i}"
    if not isinstance(name, str) or not name or name in entries:
        raise ValueError(f"Empty or duplicate name {name!r}")
    entries[name] = value
    return name


def _read_fields(cls, handle):
    return cls(*(call(f"{cls.__name__}_get_{f.name}", handle) for f in fields(cls)))


def _create(record):
    return call(
        "create_" + type(record).__name__,
        *(getattr(record, f.name) for f in fields(record)),
    )
