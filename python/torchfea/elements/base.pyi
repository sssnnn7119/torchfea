from collections.abc import Sequence

import torch

from ..component import (
    Component,
    ComponentDefinition,
    Device,
    EmptyParameters,
    EnergyProvider,
)
from ..materials import MaterialDefinition

class ElementParameters(EmptyParameters): ...

class ElementDefinition(ComponentDefinition):
    elems: torch.Tensor
    materials: dict[str, MaterialDefinition]
    material_element_indices: dict[str, torch.Tensor]
    def __init__(
        self,
        elems: torch.Tensor | Sequence[Sequence[int]],
        material: MaterialDefinition | None = None,
    ) -> None: ...
    def add_material(
        self,
        material: MaterialDefinition,
        name: str | None = None,
        element_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> str: ...
    def set_materials(
        self,
        mat: MaterialDefinition | dict[str, MaterialDefinition],
        name: str | None = None,
        element_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> None: ...
    def delete_material(self, name: str | None = None) -> None: ...
    def get_material(self, name: str | None = None) -> MaterialDefinition: ...
    @property
    def material(self) -> MaterialDefinition: ...

class BaseElementRuntime(EnergyProvider): ...

class BaseElement[P: ElementParameters](Component[P]):
    @property
    def definition(self) -> ElementDefinition: ...
    def get_definition(self) -> ElementDefinition: ...
    def get_parameters(self) -> P: ...
    @property
    def parameters(self) -> P: ...
    @parameters.setter
    def parameters(self, value: P) -> None: ...
    def set_parameters(self, parameters: P) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> BaseElementRuntime: ...
