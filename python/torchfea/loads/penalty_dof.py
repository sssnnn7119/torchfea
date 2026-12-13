from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class PenaltyDofParameters(LoadParameters):
    k: torch.Tensor
    target: torch.Tensor


@dataclass
class PenaltyDofDefinition(LoadDefinition):
    obj_name: str
    local_dof: int
    obj_type: str = "auto"


class PenaltyDofRuntime(BaseLoadRuntime):
    pass


class PenaltyDof(BaseLoad):
    Definition = PenaltyDofDefinition
    Parameters = PenaltyDofParameters
    Runtime = PenaltyDofRuntime
