"""Editable finite element assemblies and their public modeling operations."""

from __future__ import annotations

import ctypes as ct
import json
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch

from torchfea import _native

from .._binding import BindingOwner
from ..interfaces import Serializable
from ._registry import Registry, registry_view
from .boundarys import Boundary_Condition, Boundary_Condition_RP
from .constraints import Couple
from .loads import (
    BaseLoad,
    BodyForce,
    Concentrate_Force,
    Contact,
    ContactSelf,
    Moment,
    Penalty_DoF,
    Pressure,
    SingleDoFJoint,
    SphericalJoint,
    Spring_RP_Point,
    Spring_RP_RP,
)
from .obj_base import _CoordinateObject
from .part import Instance, Part
from .reference_points import ReferencePoint

if TYPE_CHECKING:
    import pyvista as pv

    from torchfea.model.boundarys.base import BaseBoundary
    from torchfea.model.constraints.base import BaseConstraint
    from torchfea.model.obj_base import BaseObj


_LOAD: int
_BOUNDARY: int
_REFERENCE: int
_COUPLE: int
_LOAD, _BOUNDARY, _REFERENCE, _COUPLE = range(4)
_PREFIX: tuple[str, str, str, str] = ("Pressure", "Boundary_Condition", "rp", "Couple")


class WorkCondition(Serializable):
    """
    Store enabled assembly objects and their current load parameters.

    Attributes:
        ins_enabled: Active state of each named instance.
        load_enabled: Active state of each named load.
        constraint_enabled: Active state of each named constraint.
        boundary_enabled: Active state of each named boundary.
        load_info: Load parameter tensors keyed by registered load names.
    """

    ins_enabled: dict[str, bool]
    load_enabled: dict[str, bool]
    constraint_enabled: dict[str, bool]
    boundary_enabled: dict[str, bool]
    load_info: dict[str, torch.Tensor]

    def __init__(self) -> None:
        """Stores the named load state of a static equilibrium."""
        self.ins_enabled = {}
        self.load_enabled = {}
        self.constraint_enabled = {}
        self.boundary_enabled = {}
        self.load_info = {}


class Assembly(BindingOwner):
    """Manage the parts, instances, conditions and loads of a finite element model."""

    _archive_namespaces: ClassVar[dict[str, str]] = {
        "parts": "part",
        "instances": "instance",
        "loads": "load",
        "boundaries": "boundary",
        "constraints": "constraint",
        "reference_points": "rp",
    }

    def _attribute_names(self) -> list[str]:
        """List the editable namespaces stored in a model archive."""
        return list(self._archive_namespaces)

    def _invalidate_model(self) -> None:
        """Discard numerical state after a registry edit."""
        self._model = None
        self._mass_entries = None

    def _registry(self, kind: str) -> Registry:
        """Bind a native registry to the Python objects used by initialization and callbacks.

        Args:
            kind: Native namespace identifying the class of objects.

        Returns:
            A registry view retaining the associated Python objects.
        """
        return registry_view(
            self, kind, self._kernel.registry(kind), self._invalidate_model
        )

    def get_parts(self) -> dict[str, Part]:
        """Return the registered parts keyed by name."""
        return dict(self._registry("part"))

    def get_instances(self) -> dict[str, Instance]:
        """Return the placed instances keyed by name."""
        return dict(self._registry("instance"))

    def get_loads(self) -> dict[str, BaseLoad]:
        """Return the loads keyed by name."""
        return dict(self._registry("load"))

    def get_boundaries(self) -> dict[str, BaseBoundary]:
        """Return the boundary conditions keyed by name."""
        return dict(self._registry("boundary"))

    def get_constraints(self) -> dict[str, BaseConstraint]:
        """Return the constraints keyed by name."""
        return dict(self._registry("constraint"))

    def get_reference_points(self) -> dict[str, ReferencePoint]:
        """Return the reference points keyed by name."""
        return dict(self._registry("rp"))

    def __init__(self, model: _native.ModelHandle | None = None) -> None:
        """
        Create an editable native assembly.

        Args:
            model: Optional numerical model to import.
        """
        self._model = model
        self._kernel = _native.Assembly()
        self._mass_entries: tuple[torch.Tensor, torch.Tensor] | None = None
        if model is not None:
            self._restore_model(model)

    def design_copy(self) -> Assembly:
        """
        Copies the model definition for callbacks that update differentiable design tensors.

        Returns:
            Design copy.
        """
        result: Self = self._deserialize(self._definition_record())
        result.initialize()
        return result

    def _register(self, registry: Registry, value: Any, name: str | None) -> str:
        """
        Adds one named definition and invalidates the compiled layout.

        Args:
            registry: Mapping of registered names to assembly objects.
            value: Value to store or convert.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        prefix: str = (
            "rp" if isinstance(value, ReferencePoint) else type(value).__name__
        )
        registered_name = registry.add(name, value, prefix)
        if isinstance(value, _CoordinateObject):
            value._assembly = self
        return registered_name

    def add_part(self, part: Part, name: str | None = None) -> None:
        """
        Registers a reusable part definition.

        Args:
            part: Part definition providing local geometry and element blocks.
            name: Name used for registration or lookup.
        """
        self._register(self._registry("part"), part, name)

    def add_instance(self, instance: Instance, name: str | None = None) -> None:
        """
        Places a reusable part in the assembly.

        Args:
            instance: Instance that owns the selected mesh region.
            name: Name used for registration or lookup.
        """
        self._register(self._registry("instance"), instance, name)
        instance.part = self._registry("part").get(instance.part_name)

    def _restore_model(self, model: _native.ModelHandle) -> None:
        """Populate the normal part and object registries from an archived native model.

        Args:
            model: Source model holding the saved mesh, boundary conditions and loads.
        """
        from .mesh_builder import restore_parts

        address, size, instance = ct.c_void_p(), ct.c_size_t(), ct.c_char_p()
        _native.check(
            _native.lib.torchfea_model_input_text(
                model.ptr, ct.byref(address), ct.byref(size)
            )
        )
        _native.check(
            _native.lib.torchfea_assembly_instance_name(model.ptr, ct.byref(instance))
        )
        parts: dict[str, Part] = restore_parts(
            model, ct.string_at(address, size.value), (instance.value or b"").decode()
        )
        # Read every archived item before registry edits invalidate the original numerical snapshot.
        items = [
            (registry, self._name(kind, index), self._read_item(kind, index))
            for kind, registry in (
                (_REFERENCE, self._registry("rp")),
                (_BOUNDARY, self._registry("boundary")),
                (_COUPLE, self._registry("constraint")),
                (_LOAD, self._registry("load")),
            )
            for index in range(self._count(kind))
        ]
        for name, part in parts.items():
            self._registry("part")[name] = part
            placement: Instance = Instance(name)
            placement.part = part
            self._register(self._registry("instance"), placement, name)
        with model.tensor_assembly() as snapshot:
            for name in _native.disabled_instances(snapshot):
                self._registry("instance")[name].enabled = False
        for registry, name, item in items:
            self._register(registry, item, name)
        # Recompile the editable assembly used for all other models on demand.
        self._model = None

    def _placed_instances(self) -> dict[str, Instance]:
        """
        Collect the placed instances in deterministic assembly order.

        Returns:
            Instances ordered by their assembly names.
        """
        return dict(sorted(self._registry("instance").items()))

    @staticmethod
    def _model_from_snapshot(
        snapshot: int, settings: _native.ModelHandle | None = None
    ) -> _native.ModelHandle:
        """Transfer a native snapshot into an owned numerical model.

        Args:
            snapshot: Native snapshot ID to release after transferring the numerical data.
            settings: Optional model supplying solver options and the execution device.

        Returns:
            An independently owned numerical model.
        """
        try:
            return _native.ModelHandle(
                _native.lib.torchfea_model_from_snapshot,
                snapshot,
                None if settings is None else settings.ptr,
            )
        finally:
            _native.lib.torchfea_assembly_release_snapshot(snapshot)

    def _ensure_model(self) -> None:
        """Initialize the assembly when it needs a numerical model."""
        if self._model is None:
            self.initialize()

    @_native.cpu_tensors()
    def initialize(self) -> None:
        """Initialize the native model objects and build their active coordinate map."""
        self._invalidate_model()
        self._model = self._model_from_snapshot(self._kernel.initialize())

    def get_RGC_offsets(self) -> list[int]:
        """Return the prefix sums of the redundant coordinate counts."""
        return self._kernel.offsets()

    def get_retained_dofs(self) -> list[torch.Tensor]:
        """Return the retained-coordinate mask for each initialized object."""
        self._ensure_model()
        return self._kernel.retained_dofs()

    def get_RGC(self, GC: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Return redundant coordinates in assembly layout order.

        Args:
            GC: Optional independent coordinates to expand. Omit to read the current state.

        Returns:
            One coordinate tensor per registered object in layout order.
        """
        if GC is None:
            return self._kernel.coordinates()
        self._ensure_model()
        return self._kernel.expand(GC)

    def get_GC(self, RGC: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Return the independent generalized coordinates in solver order.

        Args:
            RGC: Optional redundant coordinate tensors in assembly layout order.

        Returns:
            The reduced state for the supplied fields or for the current assembly.
        """
        self._ensure_model()
        if RGC is None:
            return self._kernel.generalized_coordinates()
        return self._kernel.reduce(RGC)

    @_native.cpu_tensors()
    def define_required_DoFs(self) -> None:
        """Rebuilds the active map after work conditions change and projects the last state."""
        if self._model is None or not self._kernel.offsets():
            self.initialize()
            return
        self._invalidate_model()
        self._model = self._model_from_snapshot(self._kernel.refresh_coordinates())

    def get_work_conditions(self) -> WorkCondition:
        """
        Snapshots load values by name in the current assembly.

        Returns:
            Get work conditions.
        """
        conditions: WorkCondition = WorkCondition()
        (
            conditions.ins_enabled,
            conditions.load_enabled,
            conditions.constraint_enabled,
            conditions.boundary_enabled,
            conditions.load_info,
        ) = self._kernel.work_conditions()
        return conditions

    def set_work_conditions(self, conditions: WorkCondition) -> None:
        """
        Restores the saved load parameters when replaying equilibrium.

        Args:
            conditions: Active objects and load values for this solve.
        """
        changed: bool = self._kernel.set_work_conditions(
            (
                conditions.ins_enabled,
                conditions.load_enabled,
                conditions.constraint_enabled,
                conditions.boundary_enabled,
                conditions.load_info,
            )
        )
        if changed:
            self.define_required_DoFs()

    @_native.cpu_tensors()
    def _snapshot(self, loads: torch.Tensor | None = None) -> _native.ModelHandle:
        """
        Freezes geometry, boundary conditions and load values for a numerical solve.

        Args:
            loads: Applied load parameters in assembly order.

        Returns:
            Snapshot.
        """
        self._ensure_model()
        return self._model_from_snapshot(self._kernel.snapshot(loads), self._model)

    def initialize_dynamic(self) -> None:
        """Prepare transient fields for time integration."""
        instances = list(self._placed_instances().values())
        entries = [
            i.part.get_mass_matrix(i.rotation_matrix) if i.enabled is not False else ()
            for i in instances
        ]
        self._mass_entries = _native.collect_entries(
            entries, [i.nodes.numel() for i in instances]
        )

    def assemble_mass_matrix(
        self, GC_now: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Map sparse mass entries to the independent coordinates.

        Args:
            GC_now: Current independent generalized coordinates.

        Returns:
            Sparse mass indices and values in reduced coordinates.
        """
        if self._mass_entries is None:
            self.initialize_dynamic()
        self._ensure_model()
        with self._model.tensor_assembly() as model:
            return _native.reduced_mass(model, *self._mass_entries)

    def assemble_force(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Assembles the reduced residual at the supplied redundant or generalized coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reduced residual at the supplied redundant or generalized coordinates.
        """
        GC, fields = self._evaluation_coordinates(RGC, GC)
        with self._snapshot().tensor_assembly() as snapshot:
            if fields is not None:
                return _native.assembly_field(snapshot, True, GC, None, None, fields)
            return _native.assembly_field(snapshot, True, GC)

    def get_potential_energy(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Returns the differentiable assembled potential in reduced coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Differentiable assembled potential in reduced coordinates.
        """
        GC, fields = self._evaluation_coordinates(RGC, GC)
        with self._snapshot().tensor_assembly() as snapshot:
            if fields is not None:
                return _native.potential_energy(snapshot, GC, None, None, fields)
            return _native.potential_energy(snapshot, GC)

    def assemble_Stiffness_Matrix(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns the reduced residual, COO indices, and assembled tangent values.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reduced residual, sparse tangent indices and tangent values.
        """
        GC, fields = self._evaluation_coordinates(RGC, GC)
        with self._snapshot().tensor_assembly() as snapshot:
            return _native.get_stiffness_matrix(snapshot, GC, fields)

    def _evaluation_coordinates(
        self, RGC: list[torch.Tensor] | torch.Tensor | None, GC: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep supplied RGC fields for evaluation and extract independent coordinates.

        Args:
            RGC: Per-object full coordinates or a reduced vector passed positionally.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Independent coordinates and the flattened RGC when supplied.
        """
        if isinstance(RGC, torch.Tensor):
            return RGC, None
        if RGC is not None:
            return self.get_GC(RGC), torch.cat([field.reshape(-1) for field in RGC])
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        return GC, None

    def displacement(self, GC: torch.Tensor) -> torch.Tensor:
        """
        Expands generalized coordinates to differentiable Cartesian displacements.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Displacement.
        """
        with self._snapshot().tensor_assembly() as snapshot:
            return _native.assembly_field(snapshot, False, GC)

    def get_part(self, name: str) -> Part:
        """
        Returns the native solid part with the specified name.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Native solid part with the specified name.
        """
        return self._registry("part")[name]

    def get_instance(self, name: str) -> Instance:
        """
        Returns a placed instance by its assembly name.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Placed instance by its assembly name.
        """
        return self._registry("instance")[name]

    def get_meshes(self, GC: torch.Tensor | None = None) -> dict[str, pv.DataSet]:
        """
        Builds the reference or deformed exterior mesh for visualization.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reference or deformed exterior mesh for visualization.
        """
        RGC: list[torch.Tensor] | None = self._GC2RGC(GC) if GC is not None else None
        return {
            name: ins.get_mesh(RGC) for name, ins in self._placed_instances().items()
        }

    def show_all(self, GC: torch.Tensor | None = None) -> None:
        """
        Shows all instance meshes at the supplied equilibrium coordinates.

        Args:
            GC: Independent generalized coordinates in assembly order.
        """
        import pyvista as pv

        plotter: Any = pv.Plotter()
        for mesh in self.get_meshes(GC).values():
            plotter.add_mesh(mesh, show_edges=True)
        plotter.show()

    def _count(self, kind: int) -> int:
        """
        Reads the native object count, including objects restored from archives.

        Args:
            kind: Native enumeration identifying the type of assembly entry.

        Returns:
            Native object count, including objects restored from archives.
        """
        self._ensure_model()
        count: ct.c_size_t = ct.c_size_t()
        _native.check(
            _native.lib.torchfea_assembly_item_count(
                self._model.ptr, kind, ct.byref(count)
            )
        )
        return count.value

    def _info(self, kind: int, index: int) -> _native.ItemInfo:
        """
        Reads the named object's native registration.

        Args:
            kind: Native enumeration identifying the type of assembly entry.
            index: Zero-based position in the requested collection.

        Returns:
            Named object's native registration.
        """
        info: _native.ItemInfo = _native.ItemInfo()
        _native.check(
            _native.lib.torchfea_assembly_get_item_info(
                self._model.ptr, kind, index, ct.byref(info)
            )
        )
        return info

    def _name(self, kind: int, index: int) -> str:
        """
        Resolves names in both current and earlier native archives.

        Args:
            kind: Native enumeration identifying the type of assembly entry.
            index: Zero-based position in the requested collection.

        Returns:
            Name.
        """
        return self._info(kind, index).name.decode() or f"{_PREFIX[kind]}-{index}"

    def _load_kind(self, index: int) -> int:
        """
        Identify the native load type at the given index.

        Args:
            index: Zero-based position in the requested collection.

        Returns:
            Load kind.
        """
        kind: ct.c_int32 = ct.c_int32()
        _native.check(
            _native.lib.torchfea_assembly_load_kind(
                self._model.ptr, index, ct.byref(kind)
            )
        )
        return kind.value

    def _read_item(self, kind: int, index: int) -> BaseObj:
        """Create a binding from a native solver archive entry.

        Args:
            kind: Native item family.
            index: Registration position in the archive.

        Returns:
            Model object with its native definition fields.
        """
        info: _native.ItemInfo = self._info(kind, index)
        if kind == _REFERENCE:
            return ReferencePoint(tuple(info.location))
        if kind == _COUPLE:
            return Couple(
                info.instance.decode(),
                info.set_name.decode(),
                self._name(_REFERENCE, info.reference),
            )
        if kind == _BOUNDARY:
            axes: tuple[int, ...] = tuple(
                i for i in range(6) if int(info.value) & (1 << i)
            )
            if info.reference >= 0:
                return Boundary_Condition_RP(
                    self._name(_REFERENCE, info.reference), axes
                )
            return Boundary_Condition(
                info.instance.decode(), info.set_name.decode(), axes
            )
        load_type: int = self._load_kind(index)
        tensor: ct.c_void_p = ct.c_void_p()
        _native.check(
            _native.lib.torchfea_assembly_get_load_tensor(
                self._model.ptr, index, ct.byref(tensor)
            )
        )
        value: torch.Tensor = _native.take_tensor(tensor.value)
        if load_type == 0:
            return Pressure(info.instance.decode(), info.set_name.decode(), value)
        if load_type == 1:
            return BodyForce(info.instance.decode(), info.set_name.decode(), value)
        if load_type == 4:
            target_is_reference = info.reference >= 0
            target = (
                self._name(_REFERENCE, info.reference)
                if target_is_reference
                else info.instance.decode()
            )
            namespace = "rp" if target_is_reference else "instance"
            return Penalty_DoF(target, int(info.value), value[1], value[0], namespace)
        if load_type == 5:
            return Spring_RP_RP(
                self._name(_REFERENCE, info.reference),
                self._name(_REFERENCE, int(info.value)),
                value[0],
                value[1],
            )
        if load_type == 6:
            return Spring_RP_Point(
                self._name(_REFERENCE, info.reference), value[2:], value[0], value[1]
            )
        if load_type in (7, 8):
            first = self._name(_REFERENCE, info.reference)
            second = self._name(_REFERENCE, int(info.value))
            if load_type == 7:
                return SingleDoFJoint(first, second, value[1:4], value[4:10], value[0])
            return SphericalJoint(first, second, value[1:4], value[0])
        if load_type in (9, 10):
            target = json.loads(info.set_name.decode())
            first = info.instance.decode()
            if load_type == 9:
                load = Contact(first, target["instance_name2"], target["surface_name1"],
                               target["surface_name2"], mesh_size=target["mesh_size"],
                               pair_batch_size=target["pair_batch_size"])
            else:
                load = ContactSelf(first, target["surface_name1"], target["ignore_min_normal"],
                                   target["ignore_max_normal"], target["initial_detact_ratio"],
                                   mesh_size=target["mesh_size"], pair_batch_size=target["pair_batch_size"])
            load.parameters = value
            return load
        cls: type[Concentrate_Force | Moment] = (
            Concentrate_Force if load_type == 2 else Moment
        )
        return cls(self._name(_REFERENCE, info.reference), value)

    def add_load(self, load: BaseLoad, name: str | None = None) -> str:
        """
        Registers a native load and preserves the graph of all its parameters.

        Args:
            load: The load to be added.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._registry("load"), load, name)

    def get_load(self, name: str) -> BaseLoad:
        """
        Retrieve a load from the FEA model.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Load from the FEA model.
        """
        return self._registry("load")[name]

    def add_boundary(self, boundary: BaseBoundary, name: str | None = None) -> str:
        """
        Registers constrained translations on nodes or translations and rotations on an RP.

        Args:
            boundary: Boundary condition to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._registry("boundary"), boundary, name)

    def get_boundary(self, name: str) -> BaseBoundary:
        """
        Returns the boundary with its registered degrees of freedom.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Boundary with its registered degrees of freedom.
        """
        return self._registry("boundary")[name]

    def add_reference_point(self, rp: ReferencePoint, name: str | None = None) -> str:
        """
        Registers a reference point and returns the name used by Couple.

        Args:
            rp: Reference point to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._registry("rp"), rp, name)

    def get_reference_point(self, name: str) -> ReferencePoint:
        """
        Reads a reference position from the native assembly.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Reference position from the native assembly.
        """
        return self._registry("rp")[name]

    def add_constraint(
        self, constraint: BaseConstraint, name: str | None = None
    ) -> str:
        """
        Registers a rigid coupling and returns its assembly name.

        Args:
            constraint: Kinematic constraint to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._registry("constraint"), constraint, name)

    def get_constraint(self, name: str) -> BaseConstraint:
        """
        Reads the node set and controlling reference point for a coupling.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Node set and controlling reference point for a coupling.
        """
        return self._registry("constraint")[name]

    def delete_part(self, name: str) -> None:
        """
        Removes a named part from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("part"), name)

    def delete_instance(self, name: str) -> None:
        """
        Removes a named instance from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("instance"), name)

    def delete_load(self, name: str) -> None:
        """
        Removes a named load from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("load"), name)

    def delete_reference_point(self, name: str) -> None:
        """
        Removes a named reference point from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("rp"), name)

    def delete_constraint(self, name: str) -> None:
        """
        Removes a named constraint from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("constraint"), name)

    def delete_boundary(self, name: str) -> None:
        """
        Removes a named boundary from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._registry("boundary"), name)

    def get_object(
        self, name: str, obj_type: str = "auto"
    ) -> BaseObj | Part | BaseLoad:
        """
        Retrieve an object from the assembly by its name.

        Args:
            name (str): The object name.
            obj_type (str): One of 'auto', 'instance', 'rp', 'load', 'constraint', 'boundary'.
                If 'auto', search all supported object containers and return the unique match.

        Returns:
            object: The requested assembly object.
        """
        try:
            kind: str = self._kernel.resolve(obj_type, name)
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        return self._registry(kind)[name]

    def _delete(self, registry: Registry[Any], name: str) -> None:
        """
        Remove a named definition and invalidate the cached model.

        Args:
            registry: Mapping of registered names to assembly objects.
            name: Name used for registration or lookup.
        """
        if name not in registry:
            raise ValueError(f"Unknown assembly object {name!r}")
        del registry[name]

    def add_loads(self, loads_dict: dict[str, BaseLoad]) -> None:
        """
        Adds a mapping of load names to load objects.

        Args:
            loads_dict: A dictionary where keys are load names and values are
                Load.Force_Base objects.
        """
        for name, load in loads_dict.items():
            self.add_load(load, name)

    def delete_all_loads(self) -> None:
        """Removes all load definitions."""
        self._registry("load").replace({})
