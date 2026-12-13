from collections.abc import Sequence
from typing import ClassVar

import torch

from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Device,
    Runtime,
    TensorLike,
)
from .surface import Surface, SurfaceDefinition, SurfaceRuntime
from .elements import Element3D, Element3DRuntime, ElementDefinition

class PartParameters(ComponentParameters):
    nodes: torch.Tensor
    def __init__(self, nodes: TensorLike) -> None: ...

class PartDefinition(ComponentDefinition):
    """Mesh inputs. Face numbers and local node indices start at zero."""

    parameters: PartParameters
    order: int
    elements: dict[str, ElementDefinition]
    node_sets: dict[str, torch.Tensor]
    surfaces: dict[str, SurfaceDefinition]
    def __init__(
        self,
        parameters: PartParameters,
        order: int = 1,
        elements: dict[str, ElementDefinition] = ...,
        node_sets: dict[str, torch.Tensor] = ...,
        surfaces: dict[str, SurfaceDefinition] = ...,
    ) -> None: ...
    def add_element(
        self, element: ElementDefinition, name: str | None = None
    ) -> str: ...
    def get_element(self, name: str) -> ElementDefinition: ...
    def add_node_set(
        self, node_indices: Sequence[int] | torch.Tensor, name: str | None = None
    ) -> str: ...
    def add_surface(
        self, surface: SurfaceDefinition, name: str | None = None
    ) -> str: ...
    def get_surface(self, name: str) -> SurfaceDefinition: ...

class PartRuntime(Runtime):
    def get_surface(self, name: str) -> SurfaceRuntime: ...
    def get_nodes(self) -> torch.Tensor: ...
    @property
    def nodes(self) -> torch.Tensor: ...
    def get_element(self, name: str) -> Element3DRuntime: ...

class Part(Component[PartParameters]):
    Definition: ClassVar[type[PartDefinition]]
    Parameters: ClassVar[type[PartParameters]]
    Runtime: ClassVar[type[PartRuntime]]
    @property
    def definition(self) -> PartDefinition: ...
    def get_definition(self) -> PartDefinition: ...
    def get_parameters(self) -> PartParameters: ...
    @property
    def parameters(self) -> PartParameters: ...
    @parameters.setter
    def parameters(self, value: PartParameters) -> None: ...
    def set_parameters(self, parameters: PartParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> PartRuntime: ...
    def get_nodes(self) -> torch.Tensor: ...
    @property
    def nodes(self) -> torch.Tensor: ...
    def get_element(self, name: str) -> Element3D: ...
    def get_surface(self, name: str) -> Surface: ...
