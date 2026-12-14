from __future__ import annotations

from .element_3d import Element3D, Element3DDefinition, Element3DParameters


class C3D6Parameters(Element3DParameters):
    pass


class C3D6Definition(Element3DDefinition):
    _width = 6


class C3D6(Element3D):
    Definition = C3D6Definition
    Parameters = C3D6Parameters
