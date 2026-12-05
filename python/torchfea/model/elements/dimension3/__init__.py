import sys

from . import base as C3base
from .base import Element_3D
from .brick import C3D8, C3D20
from .tetrahedral import C3D4, C3D10
from .wedge import C3D6, C3D15

# Preserve the legacy module path used by callers and pickled model definitions.
sys.modules[__name__ + ".C3base"] = C3base

__all__: list[str] = ["C3D4", "C3D6", "C3D8", "C3D10", "C3D15", "C3D20", "Element_3D"]
