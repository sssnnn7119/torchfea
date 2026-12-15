from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

import torch

from .._ffi import call, names
from ..boundarys import BaseBoundary, BoundaryDefinition, _boundaries
from ..component import (
    ComponentDefinition,
    EmptyParameters,
    _add,
    _ParameterizedComponent,
    _read_fields,
)
from ..constraints import BaseConstraint, ConstraintDefinition, Couple
from ..loads import BaseLoad, LoadDefinition, _loads
from ..part import Part, PartDefinition
from .instance import Instance, InstanceDefinition
from .reference_point import ReferencePoint, ReferencePointDefinition
from .work_condition import WorkCondition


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

    def get_model_hash(self) -> str:
        """Identify this model by its definition, independently of the solver and loads' target values."""
        return call("AssemblyDefinition_get_model_hash", self._native())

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


class Assembly(_ParameterizedComponent):
    """An initialized model with fixed inputs and a selectable work condition."""

    Definition = AssemblyDefinition
    Parameters = AssemblyParameters

    @classmethod
    def _view(cls, h, definition, *, readonly=False):
        result = cls(h, definition, None, "")
        result._readonly = readonly
        result._analysis_lock = Lock()
        return result

    def _require_writable(self):
        """Reserve callback load selection for StaticSensitivityState.apply()."""
        if self._readonly:
            raise TypeError("The objective's assembly is read-only")

    @contextmanager
    def _analysis(self):
        # ctypes releases the GIL. A nested solve must not replace a live solver or its model.
        self._handle.check("assembly")
        if not self._analysis_lock.acquire(blocking=False):
            raise RuntimeError("Analysis is already running on this assembly")
        try:
            yield
        finally:
            self._analysis_lock.release()

    def get_num_gc_dofs(self) -> int:
        return call("Assembly_get_num_gc_dofs", self._handle)

    def get_num_rgc_dofs(self) -> int:
        return call("Assembly_get_num_rgc_dofs", self._handle)

    def get_rgc_slice(self, name: str) -> tuple[int, int]:
        return call("Assembly_get_rgc_slice", self._handle, name)

    def get_free_rgc_indices(self) -> torch.Tensor:
        """Independent GC-to-RGC index vector."""
        return call("Assembly_get_free_rgc_indices", self._handle)

    def get_initial_gc(self) -> torch.Tensor:
        return call("Assembly_get_initial_gc", self._handle)

    def gc_to_rgc(self, gc: torch.Tensor) -> torch.Tensor:
        return call("Assembly_gc_to_rgc", self._handle, gc)

    def is_prepared(self) -> bool:
        """Report whether geometry and the assembly workspace have been prepared."""
        return bool(call("Assembly_is_prepared", self._handle))

    def prepare(self) -> None:
        """Prepare CPU geometry and calculation tensors for direct evaluation."""
        self._require_writable()
        with self._analysis():
            call("Assembly_prepare", self._handle)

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

    def get_rgc(self) -> torch.Tensor:
        return call("Assembly_get_rgc", self._handle)

    def apply(
        self, start: WorkCondition | None, target: WorkCondition, alpha: float = 1.0
    ) -> None:
        """Replay the load state at alpha between the parent and target."""
        self._require_writable()
        call(
            "Assembly_apply",
            self._handle,
            start._native() if start else None,
            target._native(),
            alpha,
        )

    def assemble_gc_force(self, gc: torch.Tensor) -> torch.Tensor:
        return call("Assembly_assemble_gc_force", self._handle, gc)

    def assemble_rgc_force(self, gc: torch.Tensor) -> torch.Tensor:
        return call("Assembly_assemble_rgc_force", self._handle, gc)

    def assemble_gc_system(self, gc: torch.Tensor) -> System:
        return _read_fields(
            System, call("Assembly_assemble_gc_system", self._handle, gc)
        )

    def assemble_rgc_system(self, gc: torch.Tensor) -> System:
        return _read_fields(
            System, call("Assembly_assemble_rgc_system", self._handle, gc)
        )

    def total_potential_energy(self, gc: torch.Tensor) -> torch.Tensor:
        return call("Assembly_total_potential_energy", self._handle, gc)
