from __future__ import annotations

from dataclasses import dataclass

from .base import (
    BaseConstraint,
    BaseConstraintRuntime,
    ConstraintDefinition,
    ConstraintParameters,
)


class CoupleParameters(ConstraintParameters):
    pass


@dataclass
class CoupleDefinition(ConstraintDefinition):
    instance_name: str
    node_set_name: str
    rp_name: str


class CoupleRuntime(BaseConstraintRuntime):
    pass


class Couple(BaseConstraint):
    Definition = CoupleDefinition
    Parameters = CoupleParameters
    Runtime = CoupleRuntime
