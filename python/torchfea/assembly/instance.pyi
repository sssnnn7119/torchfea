from typing import ClassVar

import torch

from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Device,
    EnergyProvider,
    TensorLike,
)
from ..part import Part

class InstanceParameters(ComponentParameters):
    translation: torch.Tensor | None
    rotation: torch.Tensor | None
    def __init__(
        self, translation: TensorLike | None = None, rotation: TensorLike | None = None
    ) -> None: ...

class InstanceDefinition(ComponentDefinition):
    part_name: str
    parameters: InstanceParameters
    def __init__(
        self, part_name: str, parameters: InstanceParameters = ...
    ) -> None: ...

class InstanceRuntime(EnergyProvider):
    def get_nodes(self) -> torch.Tensor: ...
    @property
    def nodes(self) -> torch.Tensor: ...
    def get_translation(self) -> torch.Tensor: ...
    def get_rotation_matrix(self) -> torch.Tensor: ...

class Instance(Component[InstanceParameters]):
    Definition: ClassVar[type[InstanceDefinition]]
    Parameters: ClassVar[type[InstanceParameters]]
    Runtime: ClassVar[type[InstanceRuntime]]
    @property
    def definition(self) -> InstanceDefinition: ...
    def get_definition(self) -> InstanceDefinition: ...
    def get_parameters(self) -> InstanceParameters: ...
    @property
    def parameters(self) -> InstanceParameters: ...
    @parameters.setter
    def parameters(self, value: InstanceParameters) -> None: ...
    def set_parameters(self, parameters: InstanceParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> InstanceRuntime: ...
    def get_part(self) -> Part: ...
