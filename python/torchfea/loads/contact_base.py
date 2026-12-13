from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class ContactBaseParameters(LoadParameters):
    penalty_distance_f: torch.Tensor
    penalty_factor_f: torch.Tensor
    penalty_start_g: torch.Tensor
    penalty_end_g: torch.Tensor
    penalty_threshold_h: torch.Tensor
    penalty_ratio_h: torch.Tensor


class ContactBaseDefinition(LoadDefinition):
    pass


class ContactBaseRuntime(BaseLoadRuntime):
    pass


class ContactBase(BaseLoad):
    pass
