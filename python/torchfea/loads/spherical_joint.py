from __future__ import annotations

from dataclasses import dataclass

from .penalty_joint import (
    PenaltyJoint,
    PenaltyJointDefinition,
    PenaltyJointParameters,
    PenaltyJointRuntime,
)


@dataclass
class SphericalJointParameters(PenaltyJointParameters):
    pass


@dataclass
class SphericalJointDefinition(PenaltyJointDefinition):
    pass


class SphericalJointRuntime(PenaltyJointRuntime):
    pass


class SphericalJoint(PenaltyJoint):
    Definition = SphericalJointDefinition
    Parameters = SphericalJointParameters
    Runtime = SphericalJointRuntime
