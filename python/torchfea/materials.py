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
    @classmethod
    def _read(cls, handle):
        if cls is MaterialDefinition:
            name = call("MaterialDefinition_get_type", handle)
            return _materials[name].Definition._read(handle)
        name = cls.__name__.removesuffix("Definition")
        model = _materials[name]
        parameters = model.Parameters(
            *(call(name + "Definition_get_" + f, handle) for f in model._fields)
        )
        if model is ArrudaBoyce:
            volume = call("ArrudaBoyceDefinition_get_abaqus_volume", handle)
            return ArrudaBoyceDefinition(parameters, abaqus_volume=bool(volume))
        return model.Definition(parameters)

    def _native(self):
        model = _materials[type(self).__name__.removesuffix("Definition")]
        if not isinstance(self.parameters, model.Parameters):
            raise TypeError(f"Expected {model.Parameters.__name__}")
        params = self.parameters
        values = [getattr(params, f.name) for f in fields(params)]
        if isinstance(self, ArrudaBoyceDefinition):
            values.append(self.abaqus_volume)
        return call("create_" + type(self).__name__, *values)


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
        parent = self._parent.get_runtime(device)
        if self._name is None:
            return parent.get_material()
        return parent.get_material(self._name)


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


@dataclass
class NeoHookeanLnJParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanLnJDefinition(MaterialDefinition):
    parameters: NeoHookeanLnJParameters


class NeoHookeanLnJRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookeanLnJRuntime_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookeanLnJRuntime_get_kappa", self._handle)


class NeoHookeanLnJ(MaterialsBase):
    Definition = NeoHookeanLnJDefinition
    Parameters = NeoHookeanLnJParameters
    Runtime = NeoHookeanLnJRuntime
    _fields = ("mu", "kappa")


@dataclass
class MooneyRivlinParameters(MaterialParameters):
    c10: torch.Tensor
    c01: torch.Tensor
    kappa: torch.Tensor


@dataclass
class MooneyRivlinDefinition(MaterialDefinition):
    parameters: MooneyRivlinParameters


class MooneyRivlinRuntime(MaterialsBaseRuntime):
    @property
    def c10(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_c10", self._handle)

    @property
    def c01(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_c01", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_kappa", self._handle)


class MooneyRivlin(MaterialsBase):
    Definition = MooneyRivlinDefinition
    Parameters = MooneyRivlinParameters
    Runtime = MooneyRivlinRuntime
    _fields = ("c10", "c01", "kappa")


@dataclass
class YeohParameters(MaterialParameters):
    c1: torch.Tensor
    c2: torch.Tensor
    c3: torch.Tensor
    kappa: torch.Tensor


@dataclass
class YeohDefinition(MaterialDefinition):
    parameters: YeohParameters


class YeohRuntime(MaterialsBaseRuntime):
    @property
    def c1(self) -> torch.Tensor:
        return call("YeohRuntime_get_c1", self._handle)

    @property
    def c2(self) -> torch.Tensor:
        return call("YeohRuntime_get_c2", self._handle)

    @property
    def c3(self) -> torch.Tensor:
        return call("YeohRuntime_get_c3", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("YeohRuntime_get_kappa", self._handle)


class Yeoh(MaterialsBase):
    Definition = YeohDefinition
    Parameters = YeohParameters
    Runtime = YeohRuntime
    _fields = ("c1", "c2", "c3", "kappa")


@dataclass
class GentParameters(MaterialParameters):
    mu: torch.Tensor
    Jm: torch.Tensor
    kappa: torch.Tensor


@dataclass
class GentDefinition(MaterialDefinition):
    parameters: GentParameters


class GentRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("GentRuntime_get_mu", self._handle)

    @property
    def Jm(self) -> torch.Tensor:
        return call("GentRuntime_get_jm", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("GentRuntime_get_kappa", self._handle)


class Gent(MaterialsBase):
    Definition = GentDefinition
    Parameters = GentParameters
    Runtime = GentRuntime
    _fields = ("mu", "jm", "kappa")


@dataclass
class ArrudaBoyceParameters(MaterialParameters):
    mu: torch.Tensor
    N: torch.Tensor
    kappa: torch.Tensor


@dataclass
class ArrudaBoyceDefinition(MaterialDefinition):
    parameters: ArrudaBoyceParameters
    abaqus_volume: bool = False


class ArrudaBoyceRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_mu", self._handle)

    @property
    def N(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_n", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_kappa", self._handle)


class ArrudaBoyce(MaterialsBase):
    Definition = ArrudaBoyceDefinition
    Parameters = ArrudaBoyceParameters
    Runtime = ArrudaBoyceRuntime
    _fields = ("mu", "n", "kappa")


@dataclass
class OgdenParameters(MaterialParameters):
    mu: torch.Tensor
    alpha: torch.Tensor
    kappa: torch.Tensor


@dataclass
class OgdenDefinition(MaterialDefinition):
    parameters: OgdenParameters


class OgdenRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("OgdenRuntime_get_mu", self._handle)

    @property
    def alpha(self) -> torch.Tensor:
        return call("OgdenRuntime_get_alpha", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("OgdenRuntime_get_kappa", self._handle)


class Ogden(MaterialsBase):
    Definition = OgdenDefinition
    Parameters = OgdenParameters
    Runtime = OgdenRuntime
    _fields = ("mu", "alpha", "kappa")


_materials = {
    model.__name__: model
    for model in (
        LinearElastic,
        NeoHookean,
        NeoHookeanLnJ,
        MooneyRivlin,
        Yeoh,
        Gent,
        ArrudaBoyce,
        Ogden,
    )
}
