from typing import ClassVar

import torch

from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    ComponentRuntime,
    Device,
    TensorLike,
)

class ReferencePointParameters(ComponentParameters):
    node: torch.Tensor
    def __init__(self, node: TensorLike) -> None: ...

class ReferencePointDefinition(ComponentDefinition):
    parameters: ReferencePointParameters
    def __init__(self, parameters: ReferencePointParameters) -> None: ...

class ReferencePointRuntime(ComponentRuntime):
    def get_node(self) -> torch.Tensor: ...

class ReferencePoint(Component[ReferencePointParameters]):
    Definition: ClassVar[type[ReferencePointDefinition]]
    Parameters: ClassVar[type[ReferencePointParameters]]
    Runtime: ClassVar[type[ReferencePointRuntime]]
    @property
    def definition(self) -> ReferencePointDefinition: ...
    def get_definition(self) -> ReferencePointDefinition: ...
    def get_parameters(self) -> ReferencePointParameters: ...
    @property
    def parameters(self) -> ReferencePointParameters: ...
    @parameters.setter
    def parameters(self, value: ReferencePointParameters) -> None: ...
    def set_parameters(self, parameters: ReferencePointParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> ReferencePointRuntime: ...
