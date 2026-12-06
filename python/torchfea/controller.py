"""Coordinates the native assembly, solver and model archive."""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any, Self

from torch import Tensor

from ._native import Continuation, ModelHandle, check, cpu_tensors, lib
from .interfaces import Serializable
from .io import legacy
from .io.archive import read_record, read_source, write_record
from .model import Assembly, ReferencePoint, boundarys, constraints, loads
from .model_hash import controller_hashes
from .solver import BaseSolver, StaticImplicitSolver
from .solver.baseresult import BaseResult

if TYPE_CHECKING:
    from torchfea.model.assembly import WorkCondition
    from torchfea.solver.static.result import StaticResult


class FEAController(Serializable):
    """
    Own the assembly and solver used to configure, run and archive an analysis.

    Attributes:
        assembly: Assembly providing the model geometry and registered objects.
        _solver: Solver configured to advance the assembly.
        solver: The solver used for finite element analysis.
        _assembly: Assembly to which this object is bound.
    """

    _assembly: Assembly
    _solver: BaseSolver

    def __init__(self, maximum_iteration: int = 10000) -> None:
        """
        Creates an empty controller for an assembly and solver.

        Args:
            maximum_iteration: Maximum nonlinear iterations allowed per solve
                increment.
        """
        self.assembly = None
        self._solver = None

    @classmethod
    def _from_model(cls, model: ModelHandle, definition: Any = None) -> Self:
        """
        Restores the native assembly and solver settings.

        Args:
            model: Handle to the native model definition.

        Returns:
            An instance of this class with the requested state.
        """
        self: Self = cls()
        self.assembly = (
            Assembly(model)
            if definition is None
            else Assembly._deserialize(definition["assembly"])
        )
        if definition is not None:
            self.solver = BaseSolver._deserialize_obj(definition["solver"])
            return self
        tolerance: ct.c_double
        iterations: ct.c_int32
        tolerance, iterations = ct.c_double(), ct.c_int32()
        check(
            lib.torchfea_static_solver_get_options(
                model.ptr, ct.byref(tolerance), ct.byref(iterations)
            )
        )
        controls: Continuation = Continuation()
        check(
            lib.torchfea_static_solver_get_continuation(model.ptr, ct.byref(controls))
        )
        self.solver = StaticImplicitSolver(
            iterations.value,
            tolerance.value,
            **{name: getattr(controls, name) for name, _ in controls._fields_},
        )

        return self

    def get_model_hash(self) -> str:
        """
        Returns the strict model identity including load magnitudes.

        Returns:
            Strict model identity including load magnitudes.
        """
        return controller_hashes(self)[0]

    def get_result_compatibility_hash(self) -> str:
        """
        Returns the model identity used to view results across load changes.

        Returns:
            Model identity used to view results across load changes.
        """
        return controller_hashes(self)[1]

    @property
    def model_hash(self) -> str:
        """
        Public model identity used to pair native results with a model.

        Returns:
            Text corresponding to the requested model hash.
        """
        return self.get_model_hash()

    @property
    def assembly(self) -> Assembly:
        """
        Returns the assembly associated with this controller.

        Returns:
            Assembly associated with this controller.
        """
        return self._assembly

    @assembly.setter
    def assembly(self, value: Assembly) -> None:
        """
        Set assembly owned by the controller.

        Args:
            value: Assembly owned by the controller.
        """
        self._assembly = value
        if getattr(self, "_solver", None) is not None:
            self._solver.assembly = value

    @property
    def solver(self) -> BaseSolver:
        """
        Returns this model's solver.

        Returns:
            Solver configured for the current analysis.
        """
        return self._solver

    @solver.setter
    def solver(self, value: BaseSolver) -> None:
        """
        Binds a solver to this controller's assembly.

        Args:
            value: Value to store or convert.
        """
        if value is None:
            self._solver = None
            return
        if value.assembly is not None and value.assembly is not self.assembly:
            raise ValueError("Solver is already bound to another model")
        value.assembly = self.assembly
        self._solver = value

    @classmethod
    @cpu_tensors()
    def from_inp(cls, path: str | os.PathLike[str]) -> Self:
        """
        Reads a solid-element input deck directly into a controller.

        Args:
            path: Filesystem path to the input or output file.

        Returns:
            An instance of this class with the requested state.
        """
        model: ModelHandle = ModelHandle(lib.torchfea_model_read_inp, os.fsencode(path))
        return cls._from_model(model)

    @classmethod
    @cpu_tensors()
    def load_model(cls, path: str | os.PathLike[str]) -> Self:
        """
        Restores the native assembly and solver from a model archive.

        Args:
            path: Filesystem path to the input or output file.

        Returns:
            An instance of this class with the requested state.
        """
        fields: dict[str, Any] | None = read_record(path, "model")
        definition: Any = (
            fields.get("definition")
            if fields is not None
            else legacy.model_definition(path)
        )
        return cls._from_model(
            ModelHandle(lib.torchfea_model_load, os.fsencode(path)), definition
        )

    @cpu_tensors()
    def save_model(
        self, path: str | PathLike[str], if_save_source_code: bool = True
    ) -> None:
        """
        Archives the native model, current pressure values and optional source snapshot.

        Args:
            path: Filesystem path to the input or output file.
            if_save_source_code: Whether to embed the package source snapshot in the
                archive.
        """
        self.assembly._compile()
        if isinstance(self.solver, StaticImplicitSolver):
            self.solver._configure()
        model: ModelHandle = self.assembly._snapshot()
        fields: dict[str, Any] = {"kind": "model"}
        fields["definition"] = {
            "assembly": self.assembly._definition_record(),
            "solver": self.solver._definition_record(),
        }
        write_record(path, fields, model=model.ptr, include_source=if_save_source_code)

    @cpu_tensors()
    def solve(
        self,
        GC0: Tensor | None = None,
        if_initialize: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> BaseResult:
        """
        Solves from optional initial generalized coordinates with the assembled loads.

        Args:
            GC0: Initial generalized coordinates.
            if_initialize: Whether to initialize the assembly before solving.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Saved equilibrium and its convergence diagnostics.
        """
        model_hash: str
        compatibility_hash: str
        model_hash, compatibility_hash = controller_hashes(self)
        if if_initialize:
            self.initialize()
        else:
            self.assembly.define_required_DoFs()
        result: StaticResult | BaseResult = self.solver.solve(GC0, *args, **kwargs)
        result.model_hash = model_hash
        result.compatibility_hash = compatibility_hash
        return result

    def initialize(self, *args: Any, **kwargs: Any) -> None:
        """
        Initializes material and quadrature fields of accessed element blocks.

        Args:
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.
        """
        self.assembly.initialize(*args, **kwargs)
        self.solver.initialize(self.assembly)

    def GC2RGC(self, GC: Tensor) -> list[Tensor]:
        """
        Expands independent coordinates into nodal and reference-point fields.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            GC2RGC.
        """
        return self.assembly._GC2RGC(GC)

    def RGC2GC(self, RGC: list[Tensor]) -> Tensor:
        """
        Collects the independent components of the supplied fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            RGC2GC.
        """
        return self.assembly._RGC2GC(RGC)

    def set_work_conditions(self, work_conditions: WorkCondition) -> None:
        """
        Applies a previously recorded assembly load state.

        Args:
            work_conditions: Active objects and load values for this solve.
        """
        self.assembly.set_work_conditions(work_conditions)

    def fix_nodes(self, instance: str, node_set: str) -> str:
        """
        Registers a fixed node set via the assembly.

        Args:
            instance: Instance that owns the selected mesh region.
            node_set: Name of the nodal set within the instance.

        Returns:
            Text corresponding to the requested fix nodes.
        """
        return self.assembly.add_boundary(
            boundarys.Boundary_Condition(instance, node_set)
        )

    def add_reference_point(self, location: Sequence[float]) -> int:
        """
        Registers a reference point and returns its native index.

        Args:
            location: Cartesian coordinates of the reference point.

        Returns:
            Add reference point.
        """
        name: str = self.assembly.add_reference_point(ReferencePoint(location))
        return self.assembly._definition.registry("rp").index_of(name)

    def couple(self, instance: str, node_set: str, reference_point: int) -> str:
        """
        Registers a coupling to an existing native reference index.

        Args:
            instance: Instance that owns the selected mesh region.
            node_set: Name of the nodal set within the instance.
            reference_point: Registered reference point used by the coupling or
                load.

        Returns:
            Text corresponding to the requested couple.
        """
        name: Any | str = self.assembly._definition.registry("rp").name_at(
            reference_point
        )
        return self.assembly.add_constraint(
            constraints.Couple(instance, node_set, name)
        )

    def add_pressure(
        self, instance: str, surface: str, value: Any, name: str | None = None
    ) -> str:
        """
        Registers a pressure via the assembly.

        Args:
            instance: Instance that owns the selected mesh region.
            surface: Named oriented face set on which the operation acts.
            value: Value to store or convert.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self.assembly.add_load(loads.Pressure(instance, surface, value), name)


load_model: Any = FEAController.load_model


def retrieve_source_code(path: str, path_out: str) -> None:
    """
    Extracts the build source snapshot from a native or Python model archive.

    Args:
        path: Filesystem path to the input or output file.
        path_out: The file path to save the source code to.
    """
    from pathlib import Path

    source: bytes | None = read_source(path)
    Path(path_out).write_bytes(
        source if source is not None else legacy.source_text(path)
    )
