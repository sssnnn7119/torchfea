"""Load definitions select targets. WorkCondition supplies the load values."""

from __future__ import annotations

from dataclasses import dataclass, fields
from inspect import get_annotations

import torch

from ._ffi import call
from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    EnergyProvider,
    _create,
    _read_fields,
)


class LoadParameters(ComponentParameters):
    def _native(self):
        return _create(self.clone())

    @staticmethod
    def _read(handle):
        name = call("LoadParameters_get_type", handle)
        cls = _loads[name].Parameters
        values = []
        for field in fields(cls):
            owner = next(
                base for base in cls.__mro__ if field.name in get_annotations(base)
            )
            values.append(call(owner.__name__ + "_get_" + field.name, handle))
        return cls(*values)


class LoadDefinition(ComponentDefinition):
    @staticmethod
    def _read(handle):
        cls = _loads[call("LoadDefinition_get_type", handle)].Definition
        return _read_fields(cls, handle)

    def _native(self):
        return _create(self)


class BaseLoadRuntime(EnergyProvider):
    _family = "BaseLoadRuntime"

    def get_parameter_values(self) -> torch.Tensor:
        """Flattened active load values in Jacobian column order."""
        return call("BaseLoadRuntime_get_parameter_values", self._handle)


class BaseLoad(Component):
    _lookup = "get_load"

    def get_parameters(self) -> LoadParameters | None:
        """Return explicit working parameters. Active step values live on the runtime."""
        handle = call("BaseLoad_get_parameters", self._handle)
        return LoadParameters._read(handle) if handle is not None else None

    def set_parameters(self, parameters: LoadParameters) -> None:
        self._validate(parameters)
        call("BaseLoad_set_parameters", self._handle, parameters._native())


@dataclass
class PenaltyJointParameters(LoadParameters):
    k: torch.Tensor
    connection_point: torch.Tensor


@dataclass
class PenaltyJointDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str


class PenaltyJointRuntime(BaseLoadRuntime):
    pass


class PenaltyJoint(BaseLoad):
    pass


@dataclass
class ContactBaseParameters(LoadParameters):
    penalty_distance_f: torch.Tensor
    penalty_factor_f: torch.Tensor
    penalty_start_g: torch.Tensor
    penalty_end_g: torch.Tensor
    penalty_threshold_h: torch.Tensor
    penalty_ratio_h: torch.Tensor


class ContactBaseDefinition(LoadDefinition):
    pass


class ContactBaseRuntime(BaseLoadRuntime):
    pass


class ContactBase(BaseLoad):
    pass


@dataclass
class PressureParameters(LoadParameters):
    pressure: torch.Tensor


@dataclass
class PressureDefinition(LoadDefinition):
    instance_name: str
    surface_name: str


class PressureRuntime(BaseLoadRuntime):
    pass


class Pressure(BaseLoad):
    Definition = PressureDefinition
    Parameters = PressureParameters
    Runtime = PressureRuntime


@dataclass
class ConcentrateForceParameters(LoadParameters):
    force: torch.Tensor


@dataclass
class ConcentrateForceDefinition(LoadDefinition):
    rp_name: str


class ConcentrateForceRuntime(BaseLoadRuntime):
    pass


class ConcentrateForce(BaseLoad):
    Definition = ConcentrateForceDefinition
    Parameters = ConcentrateForceParameters
    Runtime = ConcentrateForceRuntime


@dataclass
class MomentParameters(LoadParameters):
    moment: torch.Tensor


@dataclass
class MomentDefinition(LoadDefinition):
    rp_name: str


class MomentRuntime(BaseLoadRuntime):
    pass


class Moment(BaseLoad):
    Definition = MomentDefinition
    Parameters = MomentParameters
    Runtime = MomentRuntime


@dataclass
class BodyForceParameters(LoadParameters):
    force_density: torch.Tensor


@dataclass
class BodyForceDefinition(LoadDefinition):
    instance_name: str
    element_name: str


class BodyForceRuntime(BaseLoadRuntime):
    pass


class BodyForce(BaseLoad):
    Definition = BodyForceDefinition
    Parameters = BodyForceParameters
    Runtime = BodyForceRuntime


@dataclass
class PenaltyDofParameters(LoadParameters):
    k: torch.Tensor
    target: torch.Tensor


@dataclass
class PenaltyDofDefinition(LoadDefinition):
    obj_name: str
    local_dof: int
    obj_type: str = "auto"


class PenaltyDofRuntime(BaseLoadRuntime):
    pass


class PenaltyDof(BaseLoad):
    Definition = PenaltyDofDefinition
    Parameters = PenaltyDofParameters
    Runtime = PenaltyDofRuntime


@dataclass
class SpringRpRpParameters(LoadParameters):
    k: torch.Tensor
    rest_length: torch.Tensor | None = None


@dataclass
class SpringRpRpDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str


class SpringRpRpRuntime(BaseLoadRuntime):
    pass


class SpringRpRp(BaseLoad):
    Definition = SpringRpRpDefinition
    Parameters = SpringRpRpParameters
    Runtime = SpringRpRpRuntime


@dataclass
class SpringRpPointParameters(LoadParameters):
    k: torch.Tensor
    point: torch.Tensor
    rest_length: torch.Tensor | None = None


@dataclass
class SpringRpPointDefinition(LoadDefinition):
    rp_name: str


class SpringRpPointRuntime(BaseLoadRuntime):
    pass


class SpringRpPoint(BaseLoad):
    Definition = SpringRpPointDefinition
    Parameters = SpringRpPointParameters
    Runtime = SpringRpPointRuntime


@dataclass
class SphericalJointParameters(PenaltyJointParameters):
    pass


@dataclass
class SphericalJointDefinition(PenaltyJointDefinition):
    pass


class SphericalJointRuntime(PenaltyJointRuntime):
    pass


class SphericalJoint(PenaltyJoint):
    Definition = SphericalJointDefinition
    Parameters = SphericalJointParameters
    Runtime = SphericalJointRuntime


@dataclass
class SingleDoFJointParameters(PenaltyJointParameters):
    free_direction: torch.Tensor


@dataclass
class SingleDoFJointDefinition(PenaltyJointDefinition):
    pass


class SingleDoFJointRuntime(PenaltyJointRuntime):
    pass


class SingleDoFJoint(PenaltyJoint):
    Definition = SingleDoFJointDefinition
    Parameters = SingleDoFJointParameters
    Runtime = SingleDoFJointRuntime


@dataclass
class ContactParameters(ContactBaseParameters):
    pass


@dataclass
class ContactDefinition(ContactBaseDefinition):
    instance_name1: str
    instance_name2: str
    surface_name1: str
    surface_name2: str
    mesh_size: float = 1.0
    pair_batch_size: int = 256


class ContactRuntime(ContactBaseRuntime):
    pass


class Contact(ContactBase):
    Definition = ContactDefinition
    Parameters = ContactParameters
    Runtime = ContactRuntime


@dataclass
class ContactSelfParameters(ContactBaseParameters):
    pass


@dataclass
class ContactSelfDefinition(ContactBaseDefinition):
    instance_name: str
    surface_name: str
    ignore_min_normal: float = 0.5
    ignore_max_normal: float = 1.5
    initial_detect_ratio: float = 1.5
    mesh_size: float = 1.0
    pair_batch_size: int = 256


class ContactSelfRuntime(ContactBaseRuntime):
    pass


class ContactSelf(ContactBase):
    Definition = ContactSelfDefinition
    Parameters = ContactSelfParameters
    Runtime = ContactSelfRuntime


_loads = {
    cls.__name__: cls
    for cls in (
        Pressure,
        ConcentrateForce,
        Moment,
        BodyForce,
        PenaltyDof,
        SpringRpRp,
        SpringRpPoint,
        SphericalJoint,
        SingleDoFJoint,
        Contact,
        ContactSelf,
    )
}
