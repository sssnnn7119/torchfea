"""Solid blocks use part-local labels and zero-based node connectivity."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ._ffi import call, indices
from .component import Component, ComponentDefinition, EmptyParameters, EnergyProvider
from .materials import (
    MaterialDefinition,
    MaterialsBase,
    MaterialsBaseRuntime,
    _materials,
)


@dataclass
class ElementParameters(EmptyParameters):
    pass


@dataclass
class ElementDefinition(ComponentDefinition):
    element_labels: torch.Tensor
    elems: torch.Tensor
    material: MaterialDefinition

    def __post_init__(self):
        self.element_labels = indices(self.element_labels).clone()
        self.elems = indices(self.elems).clone()

    def _native(self):
        labels = indices(self.element_labels)
        rows = indices(self.elems)
        if labels.ndim != 1 or rows.shape != (labels.numel(), self._width):
            raise ValueError(f"Expected labels [n] and connectivity [n,{self._width}]")
        return call(
            "create_" + type(self).__name__,
            labels,
            labels.numel(),
            rows,
            rows.numel(),
            self.material._native(),
        )

    @staticmethod
    def _read(handle):
        model = _elements[call("ElementDefinition_get_type", handle)]
        return model.Definition(
            call("ElementDefinition_get_labels", handle),
            call("ElementDefinition_get_connectivity", handle),
            MaterialDefinition._read(call("ElementDefinition_get_material", handle)),
        )


class BaseElementRuntime(EnergyProvider):
    pass


class BaseElement(Component):
    _lookup = "get_element"


class Element3DParameters(ElementParameters):
    pass


class Element3DDefinition(ElementDefinition):
    pass


class Element3DRuntime(BaseElementRuntime):
    _family = "Element3DRuntime"

    def get_jacobian(self) -> torch.Tensor:
        return call("Element3DRuntime_get_jacobian", self._handle)

    def get_gradients(self) -> torch.Tensor:
        return call("Element3DRuntime_get_gradients", self._handle)

    def get_weights(self) -> torch.Tensor:
        return call("Element3DRuntime_get_weights", self._handle)

    def get_num_elements(self) -> int:
        return call("Element3DRuntime_get_num_elements", self._handle)

    def get_num_nodes_per_element(self) -> int:
        return call("Element3DRuntime_get_num_nodes_per_element", self._handle)

    def get_material(self) -> MaterialsBaseRuntime:
        mat = self._definition.material
        return _materials[type(mat).__name__.removesuffix("Definition")].Runtime(
            call("Element3DRuntime_get_material", self._handle), mat, self.device
        )


class Element3D(BaseElement):
    def get_material(self) -> MaterialsBase:
        mat = self._definition.material
        return _materials[type(mat).__name__.removesuffix("Definition")](
            call("Element3D_get_material", self._handle), mat, self, "material"
        )

    @property
    def material(self) -> MaterialsBase:
        return self.get_material()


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


class C3D6Parameters(Element3DParameters):
    pass


class C3D6Definition(Element3DDefinition):
    _width = 6


class C3D6Runtime(Element3DRuntime):
    pass


class C3D6(Element3D):
    Definition = C3D6Definition
    Parameters = C3D6Parameters
    Runtime = C3D6Runtime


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


class C3D15Parameters(Element3DParameters):
    pass


class C3D15Definition(Element3DDefinition):
    _width = 15


class C3D15Runtime(Element3DRuntime):
    pass


class C3D15(Element3D):
    Definition = C3D15Definition
    Parameters = C3D15Parameters
    Runtime = C3D15Runtime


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


_elements = {cls.__name__: cls for cls in (C3D4, C3D6, C3D8, C3D10, C3D15, C3D20)}


def _model(definition, order):
    name = type(definition).__name__.removesuffix("Definition")
    if order > 1:
        name = {"C3D4": "C3D10", "C3D6": "C3D15", "C3D8": "C3D20"}.get(name, name)
    return _elements[name]
