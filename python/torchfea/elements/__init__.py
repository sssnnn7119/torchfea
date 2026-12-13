"""Solid blocks use block-local rows and zero-based node connectivity."""

from . import dimension3 as dimension3
from .base import BaseElement as BaseElement
from .base import BaseElementRuntime as BaseElementRuntime
from .base import ElementDefinition as ElementDefinition
from .base import ElementParameters as ElementParameters
from .dimension3 import C3D4 as C3D4
from .dimension3 import C3D6 as C3D6
from .dimension3 import C3D8 as C3D8
from .dimension3 import C3D10 as C3D10
from .dimension3 import C3D15 as C3D15
from .dimension3 import C3D20 as C3D20
from .dimension3 import C3D4Definition as C3D4Definition
from .dimension3 import C3D4Parameters as C3D4Parameters
from .dimension3 import C3D4Runtime as C3D4Runtime
from .dimension3 import C3D6Definition as C3D6Definition
from .dimension3 import C3D6Parameters as C3D6Parameters
from .dimension3 import C3D6Runtime as C3D6Runtime
from .dimension3 import C3D8Definition as C3D8Definition
from .dimension3 import C3D8Parameters as C3D8Parameters
from .dimension3 import C3D8Runtime as C3D8Runtime
from .dimension3 import C3D10Definition as C3D10Definition
from .dimension3 import C3D10Parameters as C3D10Parameters
from .dimension3 import C3D10Runtime as C3D10Runtime
from .dimension3 import C3D15Definition as C3D15Definition
from .dimension3 import C3D15Parameters as C3D15Parameters
from .dimension3 import C3D15Runtime as C3D15Runtime
from .dimension3 import C3D20Definition as C3D20Definition
from .dimension3 import C3D20Parameters as C3D20Parameters
from .dimension3 import C3D20Runtime as C3D20Runtime
from .dimension3 import Element3D as Element3D
from .dimension3 import Element3DDefinition as Element3DDefinition
from .dimension3 import Element3DParameters as Element3DParameters
from .dimension3 import Element3DRuntime as Element3DRuntime
from .dimension3 import ElementEnergy as ElementEnergy
from .dimension3 import ElementEnergyDefinition as ElementEnergyDefinition
from .dimension3 import ElementEnergyParameters as ElementEnergyParameters
from .dimension3 import ElementEnergyRuntime as ElementEnergyRuntime

_elements = {cls.__name__: cls for cls in (C3D4, C3D6, C3D8, C3D10, C3D15, C3D20)}


def _model(definition, order):
    name = type(definition).__name__.removesuffix("Definition")
    if order > 1:
        name = {"C3D4": "C3D10", "C3D6": "C3D15", "C3D8": "C3D20"}.get(name, name)
    return _elements[name]
