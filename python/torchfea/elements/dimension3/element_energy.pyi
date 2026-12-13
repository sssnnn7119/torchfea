import torch

from ...component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Device,
    Runtime,
)

class ElementEnergyParameters(ComponentParameters): ...
class ElementEnergyDefinition(ComponentDefinition): ...

class ElementEnergyRuntime(Runtime):
    def get_potential_energy(self, u: torch.Tensor) -> torch.Tensor: ...
    def get_force_and_tangent(
        self, u: torch.Tensor, tangent: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

class ElementEnergy[P: ElementEnergyParameters](Component[P]):
    @property
    def definition(self) -> ElementEnergyDefinition: ...
    def get_definition(self) -> ElementEnergyDefinition: ...
    def get_runtime(self, device: Device = "cpu") -> ElementEnergyRuntime: ...
