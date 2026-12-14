import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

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

class ContactBase[P: ContactBaseParameters](BaseLoad[P]):
    @property
    def definition(self) -> ContactBaseDefinition: ...
    def get_definition(self) -> ContactBaseDefinition: ...
