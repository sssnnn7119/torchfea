import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

class PenaltyJointParameters(LoadParameters):
    k: torch.Tensor
    connection_point: torch.Tensor
    def __init__(self, k: TensorLike, connection_point: TensorLike) -> None: ...

class PenaltyJointDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str
    def __init__(self, rp_name1: str, rp_name2: str) -> None: ...

class PenaltyJoint[P: PenaltyJointParameters](BaseLoad[P]):
    @property
    def definition(self) -> PenaltyJointDefinition: ...
    def get_definition(self) -> PenaltyJointDefinition: ...
