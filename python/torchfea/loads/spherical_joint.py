from __future__ import annotations

from dataclasses import dataclass

from .penalty_joint import PenaltyJoint, PenaltyJointDefinition, PenaltyJointParameters


@dataclass
class SphericalJointParameters(PenaltyJointParameters):
    pass


@dataclass
class SphericalJointDefinition(PenaltyJointDefinition):
    pass


class SphericalJoint(PenaltyJoint):
    __slots__ = ()
    Definition = SphericalJointDefinition
    Parameters = SphericalJointParameters
