from __future__ import annotations

from .element_3d import (
    Element3D,
    Element3DDefinition,
    Element3DParameters,
    Element3DRuntime,
)


class C3D4Parameters(Element3DParameters):
    pass


class C3D4Definition(Element3DDefinition):
    _width = 4


class C3D4Runtime(Element3DRuntime):
    pass


class C3D4(Element3D):
    Definition = C3D4Definition
    Parameters = C3D4Parameters
    Runtime = C3D4Runtime
