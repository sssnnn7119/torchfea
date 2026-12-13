from __future__ import annotations

from .element_3d import (
    Element3D,
    Element3DDefinition,
    Element3DParameters,
    Element3DRuntime,
)


class C3D10Parameters(Element3DParameters):
    pass


class C3D10Definition(Element3DDefinition):
    _width = 10


class C3D10Runtime(Element3DRuntime):
    pass


class C3D10(Element3D):
    Definition = C3D10Definition
    Parameters = C3D10Parameters
    Runtime = C3D10Runtime
