"""Integration point material multipliers and independent solid stabilization."""

from typing import ClassVar

import torch

from .component import Device, TensorLike
from .elements import (
    ElementEnergy,
    ElementEnergyDefinition,
    ElementEnergyParameters,
    ElementEnergyRuntime,
)
from .materials import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class WeightedMaterialParameters(MaterialParameters):
    """Final constitutive multiplier in full block order, scalar, [E,1] or [E,Q]."""

    material_ratio: torch.Tensor
    def __init__(self, material_ratio: TensorLike) -> None: ...

class WeightedMaterialDefinition(MaterialDefinition):
    material: MaterialDefinition
    parameters: WeightedMaterialParameters
    def __init__(
        self, material: MaterialDefinition, parameters: WeightedMaterialParameters
    ) -> None: ...

class WeightedMaterialRuntime(MaterialsBaseRuntime):
    def get_material_ratio(self) -> torch.Tensor: ...
    @property
    def material_ratio(self) -> torch.Tensor: ...
    def get_material(self) -> MaterialsBaseRuntime: ...

class WeightedMaterial(MaterialsBase[WeightedMaterialParameters]):
    Definition: ClassVar[type[WeightedMaterialDefinition]]
    Parameters: ClassVar[type[WeightedMaterialParameters]]
    Runtime: ClassVar[type[WeightedMaterialRuntime]]
    @property
    def definition(self) -> WeightedMaterialDefinition: ...
    def get_definition(self) -> WeightedMaterialDefinition: ...
    def get_runtime(self, device: Device = "cpu") -> WeightedMaterialRuntime: ...
    def get_material(self) -> MaterialsBase: ...
    def get_volume_fraction(
        self, density: torch.Tensor, device: Device = "cpu"
    ) -> torch.Tensor:
        """Integrate physical density over the selected region on a prepared device."""

class FSkewPenaltyParameters(ElementEnergyParameters):
    """Nonnegative coefficients in full block order, scalar, [E,1] or [E,Q]."""

    penalty_factor: torch.Tensor
    def __init__(self, penalty_factor: TensorLike) -> None: ...

class FSkewPenaltyDefinition(ElementEnergyDefinition):
    parameters: FSkewPenaltyParameters
    def __init__(self, parameters: FSkewPenaltyParameters) -> None: ...

class FSkewPenaltyRuntime(ElementEnergyRuntime):
    def get_penalty_factor(self) -> torch.Tensor: ...
    @property
    def penalty_factor(self) -> torch.Tensor: ...

class FSkewPenalty(ElementEnergy[FSkewPenaltyParameters]):
    Definition: ClassVar[type[FSkewPenaltyDefinition]]
    Parameters: ClassVar[type[FSkewPenaltyParameters]]
    Runtime: ClassVar[type[FSkewPenaltyRuntime]]
    @property
    def definition(self) -> FSkewPenaltyDefinition: ...
    def get_definition(self) -> FSkewPenaltyDefinition: ...
    def get_parameters(self) -> FSkewPenaltyParameters: ...
    @property
    def parameters(self) -> FSkewPenaltyParameters: ...
    @parameters.setter
    def parameters(self, value: FSkewPenaltyParameters) -> None: ...
    def set_parameters(self, parameters: FSkewPenaltyParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> FSkewPenaltyRuntime: ...
