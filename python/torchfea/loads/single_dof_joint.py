from __future__ import annotations

from dataclasses import dataclass

import torch

from .penalty_joint import (
    PenaltyJoint,
    PenaltyJointDefinition,
    PenaltyJointParameters,
    PenaltyJointRuntime,
)


@dataclass
class SingleDoFJointParameters(PenaltyJointParameters):
    free_direction: torch.Tensor


@dataclass
class SingleDoFJointDefinition(PenaltyJointDefinition):
    pass


class SingleDoFJointRuntime(PenaltyJointRuntime):
    pass


class SingleDoFJoint(PenaltyJoint):
    Definition = SingleDoFJointDefinition
    Parameters = SingleDoFJointParameters
    Runtime = SingleDoFJointRuntime
