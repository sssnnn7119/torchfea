from __future__ import annotations

from .element_3d import (
    Element3D,
    Element3DDefinition,
    Element3DParameters,
    Element3DRuntime,
)


class C3D20Parameters(Element3DParameters):
    pass


class C3D20Definition(Element3DDefinition):
    _width = 20


class C3D20Runtime(Element3DRuntime):
    pass


class C3D20(Element3D):
    Definition = C3D20Definition
    Parameters = C3D20Parameters
    Runtime = C3D20Runtime
