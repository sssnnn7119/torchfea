from collections.abc import Sequence
from typing import NamedTuple, Never, Self

import torch

type Device = torch.device | str

type TensorLike = torch.Tensor | float | Sequence[float] | Sequence[Sequence[float]]

class ComponentParameters:
    """Independent CPU tensors. Cloning retains autograd, detached() starts a new graph."""
    @classmethod
    def _from_native(cls, values: Sequence[torch.Tensor | None]) -> Self: ...
    def clone(self) -> Self: ...
    def detached(self) -> Self: ...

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

    def get_potential_energy(self, displacement: torch.Tensor) -> torch.Tensor:
        """Use local displacements for elements and full RGC for instances and loads."""
    def get_force(self, displacement: torch.Tensor) -> ForceContribution: ...
    def get_force_and_tangent(self, displacement: torch.Tensor) -> ForceAndTangent: ...

class Component[P: ComponentParameters]:
    """Working component created during assembly construction."""
    def __init__(self, handle: Never) -> None: ...
    def get_parent(self) -> Component | None: ...
    def get_definition(self) -> ComponentDefinition: ...
    @property
    def definition(self) -> ComponentDefinition: ...
    @property
    def device(self) -> torch.device: ...
    def get_device(self) -> torch.device: ...

class _ParameterizedComponent[P: ComponentParameters](Component[P]):
    def get_parameters(self) -> P | None: ...
    @property
    def parameters(self) -> P | None: ...
    @parameters.setter
    def parameters(self, value: P) -> None: ...
    def set_parameters(self, parameters: P) -> None: ...

class _AssemblyMember[P: ComponentParameters](Component[P]):
    def get_num_rgc_dofs(self) -> int: ...
    def get_rgc_slice(self) -> tuple[int, int]: ...

class _AssemblyComponent[P: ComponentParameters](
    _AssemblyMember[P], _ParameterizedComponent[P]
): ...
