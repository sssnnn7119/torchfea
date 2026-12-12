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
    element_sets: dict[str, torch.Tensor]
    surfaces: dict[str, list[tuple[torch.Tensor, int]]]
    def __init__(
        self,
        parameters: PartParameters,
        order: int = 1,
        elements: dict[str, ElementDefinition] = ...,
        node_sets: dict[str, torch.Tensor] = ...,
        element_sets: dict[str, torch.Tensor] = ...,
        surfaces: dict[str, list[tuple[torch.Tensor, int]]] = ...,
    ) -> None: ...
    def add_element(
        self, element: ElementDefinition, name: str | None = None
    ) -> str: ...
    def get_element(self, name: str) -> ElementDefinition: ...
    def add_node_set(
        self, name: str, node_indices: Sequence[int] | torch.Tensor
    ) -> None: ...
    def add_element_set(
        self, name: str, element_labels: Sequence[int] | torch.Tensor
    ) -> None: ...
    def add_surface(
        self, name: str, element_labels: Sequence[int] | torch.Tensor, face: int
    ) -> None: ...
    def add_surface_set(
        self, name: str, elements: Sequence[tuple[Sequence[int] | torch.Tensor, int]]
    ) -> None: ...

class PartRuntime(Runtime):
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
