"""Prescribed zero displacements and rotations, using zero-based component indices."""

from .base import BaseBoundary as BaseBoundary
from .base import BoundaryDefinition as BoundaryDefinition
from .base import BoundaryParameters as BoundaryParameters
from .boundary_condition import BoundaryCondition as BoundaryCondition
from .boundary_condition import (
    BoundaryConditionDefinition as BoundaryConditionDefinition,
)
from .boundary_condition import (
    BoundaryConditionParameters as BoundaryConditionParameters,
)
from .boundary_condition_rp import BoundaryConditionRp as BoundaryConditionRp
from .boundary_condition_rp import (
    BoundaryConditionRpDefinition as BoundaryConditionRpDefinition,
)
from .boundary_condition_rp import (
    BoundaryConditionRpParameters as BoundaryConditionRpParameters,
)

_boundaries = {cls.__name__: cls for cls in (BoundaryCondition, BoundaryConditionRp)}
