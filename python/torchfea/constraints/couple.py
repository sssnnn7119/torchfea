from __future__ import annotations

from dataclasses import dataclass

from .base import BaseConstraint, ConstraintDefinition, ConstraintParameters


class CoupleParameters(ConstraintParameters):
    pass


@dataclass
class CoupleDefinition(ConstraintDefinition):
    instance_name: str
    node_set_name: str
    rp_name: str


class Couple(BaseConstraint):
    Definition = CoupleDefinition
    Parameters = CoupleParameters
