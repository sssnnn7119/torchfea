from typing import ClassVar

import torch

from ..component import TensorLike
from ..materials import MaterialDefinition, MaterialParameters, MaterialsBase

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

class WeightedMaterial(MaterialsBase[WeightedMaterialParameters]):
    Definition: ClassVar[type[WeightedMaterialDefinition]]
    Parameters: ClassVar[type[WeightedMaterialParameters]]
    @property
    def definition(self) -> WeightedMaterialDefinition: ...
    def get_definition(self) -> WeightedMaterialDefinition: ...
    def get_material(self) -> MaterialsBase: ...
    def get_volume_fraction(self, density: torch.Tensor) -> torch.Tensor:
        """Integrate physical density over the selected region on a prepared device."""

    def get_material_ratio(self) -> torch.Tensor: ...
    @property
    def material_ratio(self) -> torch.Tensor: ...
