"""Coordinates the native assembly, solver and model archive."""

import ctypes as ct
import os
import zipfile
from typing import Self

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


class FEAController(Serializable):
    _serialized_attributes = ["assembly", "solver"]

    def __init__(self, maximum_iteration=10000):
        """Creates an empty controller for an assembly and solver."""
        self.assembly: Assembly = None
        self._solver: BaseSolver = None

    @classmethod
    def _from_model(cls, model: ModelHandle):
        """Restores the native assembly and solver settings."""
        self = cls()
        self.assembly = Assembly(model)
        tolerance, iterations = ct.c_double(), ct.c_int32()
        check(
            lib.torchfea_get_solver_options(
                model.ptr, ct.byref(tolerance), ct.byref(iterations)
            )
        )
        controls = Continuation()
        check(lib.torchfea_get_continuation(model.ptr, ct.byref(controls)))
        self.solver = StaticImplicitSolver(
            iterations.value,
            tolerance.value,
            **{name: getattr(controls, name) for name, _ in controls._fields_},
        )

        return self

    def _serialize(self):
        """Uses public solver and assembly definitions for the original model checksums."""
        assembly = self.assembly
        if assembly is not None and not assembly._authored:
            assembly = assembly._editable_definition()
        return (
            {
                "assembly": self._serialize_obj(assembly),
                "solver": self._serialize_obj(self.solver),
            },
            self._get_obj_name(),
        )

    def get_model_hash(self):
        """Returns the strict model identity including load magnitudes."""
        return controller_model_hash(self)

    def get_result_compatibility_hash(self):
        """Returns the model identity used to view results across load changes."""
        return controller_result_compatibility_hash(self)

    @property
    def model_hash(self):
        return self.get_model_hash()

    @property
    def assembly(self):
        """Returns the assembly associated with this controller."""
        return self._assembly

    @assembly.setter
    def assembly(self, value):
        self._assembly = value
        if getattr(self, "_solver", None) is not None:
            self._solver.assembly = value

    @property
    def solver(self) -> BaseSolver:
        """Returns this model's solver."""
        return self._solver

    @solver.setter
    def solver(self, value: BaseSolver) -> None:
        """Binds a solver to this controller's assembly."""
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
        """Reads a solid-element input deck directly into a controller."""
        model = ModelHandle(lib.torchfea_read_inp, os.fsencode(path))
        controller = cls._from_model(model)
        if not controller.assembly._part.name:
            controller.assembly._ensure_editable_mesh()
        return controller

    @classmethod
    @cpu_tensors()
    def load_model(cls, path: str | os.PathLike[str]) -> Self:
        """Restores the native assembly and solver from a model archive."""
        from .io.legacy import read_object

        with zipfile.ZipFile(path) as archive:
            authored = "definition.npy" in archive.namelist()
        model = cls._from_model(ModelHandle(lib.torchfea_load_model, os.fsencode(path)))
        if authored:
            record = read_object(path, "definition")
            model.assembly = Assembly._deserialize(record["assembly"])
            model.solver = BaseSolver._deserialize_obj(record["solver"])
        elif not model.assembly._part.name:
            model.assembly._ensure_editable_mesh()
        return model

    @cpu_tensors()
    def save_model(self, path, if_save_source_code=True):
        """Archives the native model, current pressure values and optional source snapshot."""
        if self.assembly._authored:
            self.assembly._compile()
        if isinstance(self.solver, StaticImplicitSolver):
            self.solver._configure()
        model = self.assembly._snapshot()
        with staged_archive(path) as temporary:
            check(
                lib.torchfea_save_model_options(
                    model.ptr, os.fsencode(temporary), if_save_source_code
                )
            )

            if self.assembly._authored:
                definition = {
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
        *args,
        **kwargs,
    ) -> BaseResult:
        """Solves from optional initial generalized coordinates with the assembled loads."""
        record = self._serialize()
        from .model_hash import _canonical_serialized, stable_hash

        model_hash = stable_hash(_canonical_serialized(record))
        compatibility_hash = stable_hash(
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
        result = self.solver.solve(GC0, *args, **kwargs)
        result.model_hash = model_hash
        result.compatibility_hash = compatibility_hash
        return result

    def initialize(self, *args, **kwargs):
        """Initializes material and quadrature fields of accessed element blocks."""
        self.assembly.initialize(*args, **kwargs)
        self.solver.initialize(self.assembly)

    def GC2RGC(self, GC: Tensor) -> list[Tensor]:
        """Expands independent coordinates into nodal and reference-point fields."""
        return self.assembly._GC2RGC(GC)

    def RGC2GC(self, RGC: list[Tensor]) -> Tensor:
        """Collects the independent components of the supplied fields."""
        return self.assembly._RGC2GC(RGC)

    def set_work_conditions(self, work_conditions):
        """Applies a previously recorded assembly load state."""
        self.assembly.set_work_conditions(work_conditions)

    def fix_nodes(self, instance, node_set):
        """Registers a fixed node set via the assembly."""
        return self.assembly.add_boundary(
            boundarys.Boundary_Condition(instance, node_set)
        )

    def add_reference_point(self, location):
        """Registers a reference point and returns its native index."""
        name = self.assembly.add_reference_point(ReferencePoint(location))
        return self.assembly._index(_REFERENCE, name)

    def couple(self, instance, node_set, reference_point):
        """Registers a coupling to an existing native reference index."""
        name = self.assembly._name(_REFERENCE, reference_point)
        return self.assembly.add_constraint(
            constraints.Couple(instance, node_set, name)
        )

    def add_pressure(self, instance, surface, value, name=None):
        """Registers a pressure via the assembly."""
        return self.assembly.add_load(loads.Pressure(instance, surface, value), name)


load_model = FEAController.load_model


def retrieve_source_code(path: str, path_out: str):
    """Extracts the build source snapshot from a native or Python model archive."""
    from pathlib import Path

    import numpy as np

    from .io.legacy import read_object

    with np.load(path, allow_pickle=False) as archive:
        if "source_code" not in archive.files:
            raise ValueError("The .npz file does not contain 'source_code' key.")
        try:
            source = archive["source_code"].tobytes().decode("utf-8")
        except ValueError:
            records = read_object(path, "source_code")
            source = "".join(
                f"#========= Source code for {name} =========#\n{code}\n\n"
                for name, code in records.items()
            )
    Path(path_out).write_text(source, encoding="utf-8")
