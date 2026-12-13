from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class PenaltyJointParameters(LoadParameters):
    k: torch.Tensor
    connection_point: torch.Tensor


@dataclass
class PenaltyJointDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str


class PenaltyJointRuntime(BaseLoadRuntime):
    pass


class PenaltyJoint(BaseLoad):
    pass
