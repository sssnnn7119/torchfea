"""Material parameters are held by their material, separately for each element block."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from ._ffi import call
from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Device,
    Runtime,
)


class MaterialParameters(ComponentParameters):
    pass


class MaterialDefinition(ComponentDefinition):
    @staticmethod
    def _read(handle):
        name = call("MaterialDefinition_get_type", handle)
        model = _materials[name]
        return model.Definition(
            model.Parameters(
                *(call(name + "Definition_get_" + f, handle) for f in model._fields)
            )
        )

    def _native(self):
        model = _materials[type(self).__name__.removesuffix("Definition")]
        if not isinstance(self.parameters, model.Parameters):
            raise TypeError(f"Expected {model.Parameters.__name__}")
        params = self.parameters
        return call(
            "create_" + type(self).__name__,
            *(getattr(params, f.name) for f in fields(params)),
        )


class MaterialsBaseRuntime(Runtime):
    pass


class MaterialsBase(Component):
    def get_parameters(self) -> MaterialParameters:
        return self.Parameters(
            *(
                call(type(self).__name__ + "_get_" + f, self._handle)
                for f in self._fields
            )
        )

    def set_parameters(self, parameters: MaterialParameters) -> None:
        self._validate(parameters)
        call(
            type(self).__name__ + "_set_parameters",
            self._handle,
            *(getattr(parameters, f.name) for f in fields(parameters)),
        )

    def get_runtime(self, device: Device = "cpu") -> MaterialsBaseRuntime:
        return self._parent.get_runtime(device).get_material(self._name)


@dataclass
class LinearElasticParameters(MaterialParameters):
    E: torch.Tensor
    nu: torch.Tensor


@dataclass
class LinearElasticDefinition(MaterialDefinition):
    parameters: LinearElasticParameters


class LinearElasticRuntime(MaterialsBaseRuntime):
    @property
    def E(self) -> torch.Tensor:
        return call("LinearElasticRuntime_get_young", self._handle)

    @property
    def nu(self) -> torch.Tensor:
        return call("LinearElasticRuntime_get_poisson", self._handle)


class LinearElastic(MaterialsBase):
    Definition = LinearElasticDefinition
    Parameters = LinearElasticParameters
    Runtime = LinearElasticRuntime
    _fields = ("young", "poisson")


@dataclass
class NeoHookeanParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanDefinition(MaterialDefinition):
    parameters: NeoHookeanParameters


class NeoHookeanRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookeanRuntime_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookeanRuntime_get_kappa", self._handle)


class NeoHookean(MaterialsBase):
    Definition = NeoHookeanDefinition
    Parameters = NeoHookeanParameters
    Runtime = NeoHookeanRuntime
    _fields = ("mu", "kappa")


_materials = {"LinearElastic": LinearElastic, "NeoHookean": NeoHookean}
