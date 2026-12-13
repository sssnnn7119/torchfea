from __future__ import annotations

from .element_3d import (
    Element3D,
    Element3DDefinition,
    Element3DParameters,
    Element3DRuntime,
)


class C3D8Parameters(Element3DParameters):
    pass


class C3D8Definition(Element3DDefinition):
    _width = 8


class C3D8Runtime(Element3DRuntime):
    pass


class C3D8(Element3D):
    Definition = C3D8Definition
    Parameters = C3D8Parameters
    Runtime = C3D8Runtime
