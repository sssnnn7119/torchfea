"""The assembly definition tree, working components and native runtime views."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from weakref import WeakSet

import torch

from ._ffi import call, names
from .boundarys import BaseBoundary, BoundaryDefinition, BoundaryRuntime, _boundaries
from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    ComponentRuntime,
    Device,
    EmptyParameters,
    EnergyProvider,
    Runtime,
    _add,
)
from .constraints import (
    BaseConstraint,
    BaseConstraintRuntime,
    ConstraintDefinition,
    Couple,
)
from .loads import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters, _loads
from .part import Part, PartDefinition, PartRuntime


@dataclass
class InstanceParameters(ComponentParameters):
    translation: torch.Tensor | None = None
    rotation: torch.Tensor | None = None


@dataclass
class InstanceDefinition(ComponentDefinition):
    part_name: str
    parameters: InstanceParameters = field(default_factory=InstanceParameters)

    def _native(self):
        return call(
            "create_InstanceDefinition",
            self.part_name,
            self.parameters.translation,
            self.parameters.rotation,
        )

    @classmethod
    def _read(cls, h):
        return cls(
            call("InstanceDefinition_get_part_name", h),
            InstanceParameters(
                call("InstanceDefinition_get_translation", h),
                call("InstanceDefinition_get_rotation", h),
            ),
        )


class InstanceRuntime(EnergyProvider):
    _family = "InstanceRuntime"

    def get_nodes(self) -> torch.Tensor:
        return call("InstanceRuntime_get_nodes", self._handle)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_translation(self) -> torch.Tensor:
        return call("InstanceRuntime_get_translation", self._handle)

    def get_rotation_matrix(self) -> torch.Tensor:
        return call("InstanceRuntime_get_rotation_matrix", self._handle)


class Instance(Component):
    Definition = InstanceDefinition
    Parameters = InstanceParameters
    Runtime = InstanceRuntime
    _lookup = "get_instance"

    def get_parameters(self) -> InstanceParameters:
        return InstanceParameters(
            call("Instance_get_translation", self._handle),
            call("Instance_get_rotation", self._handle),
        )

    def set_parameters(self, parameters: InstanceParameters) -> None:
        self._validate(parameters)
        call(
            "Instance_set_parameters",
            self._handle,
            parameters.translation,
            parameters.rotation,
        )

    def get_part(self) -> Part:
        return self._parent.get_part(self._definition.part_name)


@dataclass
class ReferencePointParameters(ComponentParameters):
    node: torch.Tensor


@dataclass
class ReferencePointDefinition(ComponentDefinition):
    parameters: ReferencePointParameters

    def _native(self):
        return call("create_ReferencePointDefinition", self.parameters.node)

    @classmethod
    def _read(cls, h):
        return cls(
            ReferencePointParameters(call("ReferencePointDefinition_get_node", h))
        )


class ReferencePointRuntime(ComponentRuntime):
    _family = "ReferencePointRuntime"

    def get_node(self) -> torch.Tensor:
        return call("ReferencePointRuntime_get_node", self._handle)


class ReferencePoint(Component):
    Definition = ReferencePointDefinition
    Parameters = ReferencePointParameters
    Runtime = ReferencePointRuntime
    _lookup = "get_reference_point"

    def get_parameters(self) -> ReferencePointParameters:
        return ReferencePointParameters(call("ReferencePoint_get_node", self._handle))

    def set_parameters(self, parameters: ReferencePointParameters) -> None:
        self._validate(parameters)
        call("ReferencePoint_set_parameters", self._handle, parameters.node)


@dataclass
class WorkCondition:
    """Absolute targets for every load in a named step."""

    name: str
    load_parameters: dict[str, LoadParameters] = field(default_factory=dict)

    def set_load_parameters(self, name: str, parameters: LoadParameters) -> None:
        self.load_parameters[name] = parameters

    def _native(self):
        step = call("create_WorkCondition", self.name)
        for name, params in self.load_parameters.items():
            if not isinstance(params, LoadParameters):
                raise TypeError(f"Expected LoadParameters for {name}")
            call("WorkCondition_set_load_parameters", step, name, params._native())
        return step

    @classmethod
    def _read(cls, h):
        return cls(
            call("WorkCondition_get_name", h),
            {
                name: LoadParameters._read(
                    call("WorkCondition_get_load_parameters", h, name)
                )
                for name in names(h, "WorkCondition_get_load")
            },
        )


@dataclass
class System:
    """Force vector and uncoalesced COO tangent at the same configuration."""

    force: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor

    @property
    def stiffness(self) -> torch.Tensor:
        n = self.force.numel()
        return torch.sparse_coo_tensor(self.indices, self.values, (n, n)).coalesce()

    @classmethod
    def _read(cls, h):
        return cls(
            call("System_get_force", h),
            call("System_get_indices", h),
            call("System_get_values", h),
        )


@dataclass
class AssemblyParameters(EmptyParameters):
    pass


@dataclass
class AssemblyDefinition(ComponentDefinition):
    """Named inputs for the next build. Modify these to change the persistent model."""

    parts: dict[str, PartDefinition] = field(default_factory=dict)
    instances: dict[str, InstanceDefinition] = field(default_factory=dict)
    reference_points: dict[str, ReferencePointDefinition] = field(default_factory=dict)
    loads: dict[str, LoadDefinition] = field(default_factory=dict)
    constraints: dict[str, ConstraintDefinition] = field(default_factory=dict)
    boundaries: dict[str, BoundaryDefinition] = field(default_factory=dict)
    parameters: AssemblyParameters = field(default_factory=AssemblyParameters)

    def add_part(self, part: PartDefinition, name: str | None = None) -> str:
        return _add(self.parts, part, name, PartDefinition)

    def get_part(self, name: str) -> PartDefinition:
        return self.parts[name]

    def delete_part(self, name: str) -> None:
        del self.parts[name]

    def add_instance(
        self, instance: InstanceDefinition, name: str | None = None
    ) -> str:
        return _add(self.instances, instance, name, InstanceDefinition)

    def get_instance(self, name: str) -> InstanceDefinition:
        return self.instances[name]

    def delete_instance(self, name: str) -> None:
        del self.instances[name]

    def add_reference_point(
        self, reference_point: ReferencePointDefinition, name: str | None = None
    ) -> str:
        return _add(
            self.reference_points, reference_point, name, ReferencePointDefinition
        )

    def get_reference_point(self, name: str) -> ReferencePointDefinition:
        return self.reference_points[name]

    def delete_reference_point(self, name: str) -> None:
        del self.reference_points[name]

    def add_load(self, load: LoadDefinition, name: str | None = None) -> str:
        return _add(self.loads, load, name, LoadDefinition)

    def get_load(self, name: str) -> LoadDefinition:
        return self.loads[name]

    def delete_load(self, name: str) -> None:
        del self.loads[name]

    def add_constraint(
        self, constraint: ConstraintDefinition, name: str | None = None
    ) -> str:
        return _add(self.constraints, constraint, name, ConstraintDefinition)

    def get_constraint(self, name: str) -> ConstraintDefinition:
        return self.constraints[name]

    def delete_constraint(self, name: str) -> None:
        del self.constraints[name]

    def add_boundary(
        self, boundary: BoundaryDefinition, name: str | None = None
    ) -> str:
        return _add(self.boundaries, boundary, name, BoundaryDefinition)

    def get_boundary(self, name: str) -> BoundaryDefinition:
        return self.boundaries[name]

    def delete_boundary(self, name: str) -> None:
        del self.boundaries[name]

    def _native(self):
        handle = call("create_AssemblyDefinition")
        for kind, attr, definition in _groups:
            for name, child in getattr(self, attr).items():
                if not isinstance(child, definition):
                    raise TypeError(f"Expected {definition.__name__} for {name}")
                call("AssemblyDefinition_set_" + kind, handle, name, child._native())
        return handle

    @classmethod
    def _read(cls, handle):
        result = cls()
        for kind, attr, definition in _groups:
            prefix = "AssemblyDefinition_get_" + kind
            for name in names(handle, prefix):
                getattr(result, attr)[name] = definition._read(
                    call(prefix, handle, name)
                )
        return result


_groups = (
    ("part", "parts", PartDefinition),
    ("instance", "instances", InstanceDefinition),
    ("reference_point", "reference_points", ReferencePointDefinition),
    ("load", "loads", LoadDefinition),
    ("constraint", "constraints", ConstraintDefinition),
    ("boundary", "boundaries", BoundaryDefinition),
)


class AssemblyRuntime(Runtime):
    """A prepared device snapshot. All assembly operations take reduced coordinates."""

    @classmethod
    def _view(cls, h, definition, readonly=False):
        obj = cls(h, definition, torch.device(call("AssemblyRuntime_get_device", h)))
        obj._readonly = readonly
        return obj

    def get_part(self, name: str) -> PartRuntime:
        definition = self._definition.parts[name]
        return Part.Runtime(
            call("AssemblyRuntime_get_part", self._handle, name),
            definition,
            self.device,
        )

    def get_instance(self, name: str) -> InstanceRuntime:
        definition = self._definition.instances[name]
        return Instance.Runtime(
            call("AssemblyRuntime_get_instance", self._handle, name),
            definition,
            self.device,
        )

    def get_reference_point(self, name: str) -> ReferencePointRuntime:
        definition = self._definition.reference_points[name]
        return ReferencePoint.Runtime(
            call("AssemblyRuntime_get_reference_point", self._handle, name),
            definition,
            self.device,
        )

    def get_load(self, name: str) -> BaseLoadRuntime:
        definition = self._definition.loads[name]
        return _loads[type(definition).__name__.removesuffix("Definition")].Runtime(
            call("AssemblyRuntime_get_load", self._handle, name),
            definition,
            self.device,
        )

    def get_constraint(self, name: str) -> BaseConstraintRuntime:
        definition = self._definition.constraints[name]
        return Couple.Runtime(
            call("AssemblyRuntime_get_constraint", self._handle, name),
            definition,
            self.device,
        )

    def get_boundary(self, name: str) -> BoundaryRuntime:
        definition = self._definition.boundaries[name]
        return _boundaries[
            type(definition).__name__.removesuffix("Definition")
        ].Runtime(
            call("AssemblyRuntime_get_boundary", self._handle, name),
            definition,
            self.device,
        )

    def get_num_gc_dofs(self) -> int:
        return call("AssemblyRuntime_get_num_gc_dofs", self._handle)

    def get_num_rgc_dofs(self) -> int:
        return call("AssemblyRuntime_get_num_rgc_dofs", self._handle)

    def get_rgc_slice(self, name: str) -> tuple[int, int]:
        return call("AssemblyRuntime_get_rgc_slice", self._handle, name)

    def get_free_rgc_indices(self) -> torch.Tensor:
        """Independent GC-to-RGC index vector."""
        return call("AssemblyRuntime_get_free_rgc_indices", self._handle)

    def get_initial_gc(self) -> torch.Tensor:
        return call("AssemblyRuntime_get_initial_gc", self._handle)

    def get_rgc(self) -> torch.Tensor:
        return call("AssemblyRuntime_get_rgc", self._handle)

    def apply(
        self, start: WorkCondition | None, target: WorkCondition, alpha: float = 1.0
    ) -> None:
        """Replay the load state at alpha between the parent and target."""
        if self._readonly:
            raise TypeError("The objective's runtime is read-only")
        call(
            "AssemblyRuntime_apply",
            self._handle,
            start._native() if start else None,
            target._native(),
            alpha,
        )

    def gc_to_rgc(self, gc: torch.Tensor) -> torch.Tensor:
        return call("AssemblyRuntime_gc_to_rgc", self._handle, gc)

    def assemble_gc_force(self, gc: torch.Tensor) -> torch.Tensor:
        return call("AssemblyRuntime_assemble_gc_force", self._handle, gc)

    def assemble_rgc_force(self, gc: torch.Tensor) -> torch.Tensor:
        return call("AssemblyRuntime_assemble_rgc_force", self._handle, gc)

    def assemble_gc_system(self, gc: torch.Tensor) -> System:
        return System._read(
            call("AssemblyRuntime_assemble_gc_system", self._handle, gc)
        )

    def assemble_rgc_system(self, gc: torch.Tensor) -> System:
        return System._read(
            call("AssemblyRuntime_assemble_rgc_system", self._handle, gc)
        )

    def total_potential_energy(self, gc: torch.Tensor) -> torch.Tensor:
        return call("AssemblyRuntime_total_potential_energy", self._handle, gc)


class Assembly(Component):
    """Working model. Parameter updates retain autograd history."""

    Definition = AssemblyDefinition
    Parameters = AssemblyParameters
    Runtime = AssemblyRuntime

    @classmethod
    def _view(cls, h, definition):
        result = cls(h, definition, None, "")
        result._runtimes = WeakSet()
        result._analysis_lock = Lock()
        return result

    @contextmanager
    def _analysis(self):
        # ctypes releases the GIL. A nested solve must not replace a live solver or its runtimes.
        self._handle.check("assembly")
        if not self._analysis_lock.acquire(blocking=False):
            raise RuntimeError("Analysis is already running on this assembly")
        try:
            yield
        finally:
            self._analysis_lock.release()

    def _invalidate_runtimes(self):
        for handle in self._runtimes:
            handle.expire()
        self._runtimes.clear()

    def build_runtimes(self, devices: Sequence[Device] | Device = ("cpu",)) -> None:
        if isinstance(devices, (str, torch.device)):
            devices = [devices]
        with self._analysis():
            self._invalidate_runtimes()
            call("Assembly_build_runtimes", self._handle, devices, len(devices))

    def get_runtime(self, device: Device = "cpu") -> AssemblyRuntime:
        handle = call("Assembly_get_runtime", self._handle, device)
        self._runtimes.add(handle)
        return AssemblyRuntime._view(handle, self._definition)

    def get_part(self, name: str) -> Part:
        definition = self._definition.parts[name]
        return Part(
            call("Assembly_get_part", self._handle, name), definition, self, name
        )

    def get_instance(self, name: str) -> Instance:
        definition = self._definition.instances[name]
        return Instance(
            call("Assembly_get_instance", self._handle, name), definition, self, name
        )

    def get_reference_point(self, name: str) -> ReferencePoint:
        definition = self._definition.reference_points[name]
        return ReferencePoint(
            call("Assembly_get_reference_point", self._handle, name),
            definition,
            self,
            name,
        )

    def get_load(self, name: str) -> BaseLoad:
        definition = self._definition.loads[name]
        return _loads[type(definition).__name__.removesuffix("Definition")](
            call("Assembly_get_load", self._handle, name), definition, self, name
        )

    def get_constraint(self, name: str) -> BaseConstraint:
        definition = self._definition.constraints[name]
        return Couple(self._handle, definition, self, name)

    def get_boundary(self, name: str) -> BaseBoundary:
        definition = self._definition.boundaries[name]
        return _boundaries[type(definition).__name__.removesuffix("Definition")](
            self._handle, definition, self, name
        )
