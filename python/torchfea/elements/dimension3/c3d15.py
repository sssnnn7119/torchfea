from __future__ import annotations

from .element_3d import Element3D, Element3DDefinition, Element3DParameters


class C3D15Parameters(Element3DParameters):
    pass


class C3D15Definition(Element3DDefinition):
    _width = 15


class C3D15(Element3D):
    Definition = C3D15Definition
    Parameters = C3D15Parameters
