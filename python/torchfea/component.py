"""Common protocols for persistent inputs, working models and device caches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from typing import Self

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
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    tensor = value.cpu().clone()
                else:
                    tensor = torch.as_tensor(
                        value, device="cpu", dtype=torch.float64
                    ).clone()
                setattr(self, field.name, tensor)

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


class Runtime:
    """View of one native calculation snapshot. Obtained from a prepared parent."""

    def __init__(
        self, handle: Handle, definition: ComponentDefinition, device: torch.device
    ):
        self._handle = handle
        self._definition = definition
        self._device = device

    @property
    def device(self) -> torch.device:
        return self.get_device()

    def get_device(self) -> torch.device:
        self._handle.check(self._handle.kind)
        return self._device


class ComponentRuntime(Runtime):
    """A runtime participating in full-coordinate numbering."""

    def get_num_rgc_dofs(self) -> int:
        begin, end = self.get_rgc_slice()
        return end - begin

    def get_rgc_slice(self) -> tuple[int, int]:
        return tuple(call(self._family + "_get_rgc_slice", self._handle).tolist())


class EnergyProvider(ComponentRuntime):
    """A component contributing energy, force and tangent to the assembly."""


class Component:
    """Working component created during assembly construction."""

    Parameters = EmptyParameters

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

    def get_parent(self) -> Component | None:
        return self._parent

    def get_definition(self) -> ComponentDefinition:
        return self._definition

    @property
    def definition(self) -> ComponentDefinition:
        return self.get_definition()

    def get_parameters(self) -> ComponentParameters | None:
        return self.Parameters()

    def set_parameters(self, parameters: ComponentParameters) -> None:
        self._validate(parameters)

    def _validate(self, parameters):
        if not isinstance(parameters, self.Parameters):
            raise TypeError(f"Expected {self.Parameters.__name__}")

    @property
    def parameters(self) -> ComponentParameters | None:
        return self.get_parameters()

    @parameters.setter
    def parameters(self, value: ComponentParameters) -> None:
        self.set_parameters(value)

    def get_runtime(self, device: Device = "cpu") -> Runtime:
        parent = self._parent.get_runtime(device)
        return getattr(parent, self._lookup)(self._name)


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


def _read_fields(cls, handle, prefix=None):
    return cls(
        *(
            call((prefix or cls.__name__) + "_get_" + f.name, handle)
            for f in fields(cls)
        )
    )


def _create(record):
    return call(
        "create_" + type(record).__name__,
        *(getattr(record, f.name) for f in fields(record)),
    )
