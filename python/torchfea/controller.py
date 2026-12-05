"""Coordinates the native assembly, solver and model archive."""

from __future__ import annotations

import ctypes as ct
import os
import zipfile
from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
from torch import Tensor

from ._native import Continuation, ModelHandle, check, cpu_tensors, lib
from .interfaces import Serializable
from .io.archive import staged_archive
from .model import Assembly, ReferencePoint, boundarys, constraints, loads
from .model.assembly import _REFERENCE
from .model_hash import controller_model_hash, controller_result_compatibility_hash
from .solver import BaseSolver, StaticImplicitSolver
from .solver.baseresult import BaseResult

if TYPE_CHECKING:
    from torchfea.model.assembly import WorkCondition
    from torchfea.solver.static.result import StaticResult


class FEAController(Serializable):
    """
    Own the assembly and solver used to configure, run and archive an analysis.

    Attributes:
        _serialized_attributes: Attributes included in the serialized definition.
        assembly: Assembly providing the model geometry and registered objects.
        _solver: Solver configured to advance the assembly.
        solver: The solver used for finite element analysis.
        _assembly: Assembly to which this object is bound.
    """

    _serialized_attributes: ClassVar[list[str]] = ["assembly", "solver"]

    def __init__(self, maximum_iteration: int = 10000) -> None:
        """
        Creates an empty controller for an assembly and solver.

        Args:
            maximum_iteration: Maximum nonlinear iterations allowed per solve
                increment.
        """
        self.assembly: Assembly = None
        self._solver: BaseSolver = None

    @classmethod
    def _from_model(cls, model: ModelHandle) -> Self:
        """
        Restores the native assembly and solver settings.

        Args:
            model: Handle to the native model definition.

        Returns:
            An instance of this class with the requested state.
        """
        self: Self = cls()
        self.assembly = Assembly(model)
        tolerance: ct.c_double
        iterations: ct.c_int32
        tolerance, iterations = ct.c_double(), ct.c_int32()
        check(
            lib.torchfea_get_solver_options(
                model.ptr, ct.byref(tolerance), ct.byref(iterations)
            )
        )
        controls: Continuation = Continuation()
        check(lib.torchfea_get_continuation(model.ptr, ct.byref(controls)))
        self.solver = StaticImplicitSolver(
            iterations.value,
            tolerance.value,
            **{name: getattr(controls, name) for name, _ in controls._fields_},
        )

        return self

    def _serialize(self) -> tuple[dict[str, Any], str]:
        """
        Uses public solver and assembly definitions for the original model checksums.

        Returns:
            Serialized values and type information used for reconstruction.
        """
        assembly: Assembly = self.assembly
        if assembly is not None and not assembly._authored:
            assembly = assembly._editable_definition()
        return (
            {
                "assembly": self._serialize_obj(assembly),
                "solver": self._serialize_obj(self.solver),
            },
            self._get_obj_name(),
        )

    def get_model_hash(self) -> str:
        """
        Returns the strict model identity including load magnitudes.

        Returns:
            Strict model identity including load magnitudes.
        """
        return controller_model_hash(self)

    def get_result_compatibility_hash(self) -> str:
        """
        Returns the model identity used to view results across load changes.

        Returns:
            Model identity used to view results across load changes.
        """
        return controller_result_compatibility_hash(self)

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
        self._assembly: Assembly = value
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
        model: ModelHandle = ModelHandle(lib.torchfea_read_inp, os.fsencode(path))
        controller: Self = cls._from_model(model)
        if not controller.assembly._part.name:
            controller.assembly._ensure_editable_mesh()
        return controller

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
        from .io.legacy import read_object

        with zipfile.ZipFile(path) as archive:
            authored: bool = "definition.npy" in archive.namelist()
        model: Self = cls._from_model(
            ModelHandle(lib.torchfea_load_model, os.fsencode(path))
        )
        if authored:
            record: Any = read_object(path, "definition")
            model.assembly = Assembly._deserialize(record["assembly"])
            model.solver = BaseSolver._deserialize_obj(record["solver"])
        elif not model.assembly._part.name:
            model.assembly._ensure_editable_mesh()
        return model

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
        if self.assembly._authored:
            self.assembly._compile()
        if isinstance(self.solver, StaticImplicitSolver):
            self.solver._configure()
        model: ModelHandle = self.assembly._snapshot()
        with staged_archive(path) as temporary:
            check(
                lib.torchfea_save_model_options(
                    model.ptr, os.fsencode(temporary), if_save_source_code
                )
            )

            if self.assembly._authored:
                definition: dict[str, tuple[dict[str, Any], str]] = {
                    "assembly": self.assembly._definition_record(),
                    "solver": self.solver._definition_record(),
                }
                with (
                    zipfile.ZipFile(
                        temporary, "a", compression=zipfile.ZIP_DEFLATED
                    ) as archive,
                    archive.open("definition.npy", "w") as stream,
                ):
                    np.save(stream, np.array(definition, dtype=object))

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
        record: tuple[dict[str, Any], str] = self._serialize()
        from .model_hash import _canonical_serialized, stable_hash

        model_hash: str = stable_hash(_canonical_serialized(record))
        compatibility_hash: str = stable_hash(
            _canonical_serialized(record, ignore_load_parameters=True)
        )
        if if_initialize and (
            self.assembly._authored
            or self.assembly._part._elements is not None
            or not isinstance(self.solver, StaticImplicitSolver)
        ):
            self.initialize()
        elif not if_initialize:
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
        return self.assembly._index(_REFERENCE, name)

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
        name: Any | str = self.assembly._name(_REFERENCE, reference_point)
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

    import numpy as np

    from .io.legacy import read_object

    with np.load(path, allow_pickle=False) as archive:
        if "source_code" not in archive.files:
            raise ValueError("The .npz file does not contain 'source_code' key.")
        try:
            source: str = archive["source_code"].tobytes().decode("utf-8")
        except ValueError:
            records: Any = read_object(path, "source_code")
            source = "".join(
                f"#========= Source code for {name} =========#\n{code}\n\n"
                for name, code in records.items()
            )
    Path(path_out).write_text(source, encoding="utf-8")
