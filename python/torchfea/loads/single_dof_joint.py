from __future__ import annotations

from dataclasses import dataclass

import torch

from .penalty_joint import PenaltyJoint, PenaltyJointDefinition, PenaltyJointParameters


@dataclass
class SingleDoFJointParameters(PenaltyJointParameters):
    free_direction: torch.Tensor


@dataclass
class SingleDoFJointDefinition(PenaltyJointDefinition):
    pass


class SingleDoFJoint(PenaltyJoint):
    __slots__ = ()
    Definition = SingleDoFJointDefinition
    Parameters = SingleDoFJointParameters
