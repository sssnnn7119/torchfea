from typing import ClassVar

import torch

from ..component import (
    ComponentDefinition,
    ComponentParameters,
    TensorLike,
    _AssemblyComponent,
)

class ReferencePointParameters(ComponentParameters):
    node: torch.Tensor
    def __init__(self, node: TensorLike) -> None: ...

class ReferencePointDefinition(ComponentDefinition):
    parameters: ReferencePointParameters
    def __init__(self, parameters: ReferencePointParameters) -> None: ...

class ReferencePoint(_AssemblyComponent[ReferencePointParameters]):
    Definition: ClassVar[type[ReferencePointDefinition]]
    Parameters: ClassVar[type[ReferencePointParameters]]
    @property
    def definition(self) -> ReferencePointDefinition: ...
    def get_definition(self) -> ReferencePointDefinition: ...
    def get_parameters(self) -> ReferencePointParameters: ...
    @property
    def parameters(self) -> ReferencePointParameters: ...
    def get_node(self) -> torch.Tensor: ...
    def get_translation_indices(self) -> torch.Tensor: ...
