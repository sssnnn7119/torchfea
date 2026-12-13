import torch

from ..component import Device, TensorLike
from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters

class ContactBaseParameters(LoadParameters):
    penalty_distance_f: torch.Tensor
    penalty_factor_f: torch.Tensor
    penalty_start_g: torch.Tensor
    penalty_end_g: torch.Tensor
    penalty_threshold_h: torch.Tensor
    penalty_ratio_h: torch.Tensor
    def __init__(
        self,
        penalty_distance_f: TensorLike,
        penalty_factor_f: TensorLike,
        penalty_start_g: TensorLike,
        penalty_end_g: TensorLike,
        penalty_threshold_h: TensorLike,
        penalty_ratio_h: TensorLike,
    ) -> None: ...

class ContactBaseDefinition(LoadDefinition): ...
class ContactBaseRuntime(BaseLoadRuntime): ...

class ContactBase[P: ContactBaseParameters](BaseLoad[P]):
    @property
    def definition(self) -> ContactBaseDefinition: ...
    def get_definition(self) -> ContactBaseDefinition: ...
    def get_parameters(self) -> P | None: ...
    @property
    def parameters(self) -> P | None: ...
    @parameters.setter
    def parameters(self, value: P) -> None: ...
    def set_parameters(self, parameters: P) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> ContactBaseRuntime: ...
