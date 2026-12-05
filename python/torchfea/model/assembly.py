"""Forwards registration and lookup of assembly objects to the native model."""

import ctypes as ct

import torch

from .._native import Array, ItemInfo, ModelHandle, check, lib
from .boundarys import Boundary_Condition
from .constraints import Couple
from .fields import Field, evaluate_field
from .loads import Pressure
from .part import Instance, Part
from .reference_points import ReferencePoint

_PRESSURE, _BOUNDARY, _REFERENCE, _COUPLE = range(4)
_PREFIX = ("Pressure", "Boundary_Condition", "rp", "Couple")


class WorkCondition:
    def __init__(self):
        """Stores the named load state of a static equilibrium."""
        self.load_info: dict[str, torch.Tensor] = {}
        self._unnamed_values: torch.Tensor | None = (
            None  # Earlier NPZ files used insertion order.
        )


class Assembly:
    def __init__(self, model):
        """Borrows a native model and owns its Python design-tensor references."""
        self._model = model
        self._pressure_tensors = {}
        name = ct.c_char_p()
        check(lib.torchfea_instance_name(model.ptr, ct.byref(name)))
        assert name.value is not None
        self._part = Part(model, name.value.decode())
        self._instance = Instance(self._part)

    def _variables(self):
        """Collects the continuous inputs of the currently implemented assembly blocks."""
        return self._part.nodes, self._pressures()

    def get_work_conditions(self):
        """Snapshots load values by name in the current assembly."""
        conditions = WorkCondition()
        for i, value in enumerate(self._pressures()):
            conditions.load_info[self._name(_PRESSURE, i)] = (
                value.detach().reshape(1).clone()
            )
        return conditions

    def set_work_conditions(self, conditions):
        """Restores the saved load parameters when replaying equilibrium."""
        if conditions._unnamed_values is not None:
            values = conditions._unnamed_values
            if len(values) != self._count(_PRESSURE):
                raise ValueError("Archived loads do not match the model")
        else:
            names = [self._name(_PRESSURE, i) for i in range(self._count(_PRESSURE))]
            if set(names) != conditions.load_info.keys():
                raise ValueError("Archived load names do not match the model")
            values = [conditions.load_info[name].reshape(()) for name in names]
        for i, value in enumerate(values):
            self._set_pressure(i, value)

    def _snapshot(self, loads=None):
        """Freezes geometry, boundary conditions and load values for a numerical solve."""
        nodes = self._part._design_nodes
        model = (
            self._model.clone()
            if nodes is None
            else ModelHandle(
                lib.torchfea_with_nodes, self._model.ptr, Array.borrow(nodes)
            )
        )
        values = self._pressures() if loads is None else loads
        if values.numel() != self._count(_PRESSURE):
            raise ValueError("Load count does not match the model")
        for index, value in enumerate(values):
            check(lib.torchfea_set_pressure(model.ptr, index, value.detach().item()))
        return model

    def assemble_force(self, GC):
        """Assembles the reduced equilibrium residual with its design-variable graph."""
        return evaluate_field(Field.FORCE, self._model, GC, *self._variables())

    def displacement(self, GC):
        """Expands generalized coordinates to differentiable Cartesian displacements."""
        return evaluate_field(Field.DISPLACEMENT, self._model, GC, *self._variables())

    def get_part(self, name):
        """Returns the native C3D4 part with the specified name."""
        if name != self._part.name:
            raise KeyError(name)
        return self._part

    def get_instance(self, name):
        """Returns the single imported native instance."""
        self.get_part(name)
        return self._instance

    def get_meshes(self, GC=None):
        """Builds the reference or deformed exterior mesh for visualization."""
        mesh = self._part.get_mesh()
        if GC is not None:
            with torch.no_grad():
                positions = self._part.nodes + self.displacement(GC)
            if "vtkOriginalPointIds" in mesh.point_data:
                positions = positions[mesh.point_data["vtkOriginalPointIds"]]
            mesh.points = positions.numpy()
        return {self._part.name: mesh}

    def show_all(self, GC=None):
        """Shows all instance meshes at the supplied equilibrium coordinates."""
        import pyvista as pv

        plotter = pv.Plotter()
        for mesh in self.get_meshes(GC).values():
            plotter.add_mesh(mesh, show_edges=True)
        plotter.show()

    def _count(self, kind):
        """Reads the native object count, including objects restored from archives."""
        count = ct.c_size_t()
        check(lib.torchfea_item_count(self._model.ptr, kind, ct.byref(count)))
        return count.value

    def _info(self, kind, index):
        """Reads the named object's native registration."""
        info = ItemInfo()
        check(lib.torchfea_get_item_info(self._model.ptr, kind, index, ct.byref(info)))
        return info

    def _name(self, kind, index):
        """Resolves names in both current and earlier native archives."""
        return self._info(kind, index).name.decode() or f"{_PREFIX[kind]}-{index}"

    def _index(self, kind, name):
        """Resolves a public object name to its native insertion index."""
        for index in range(self._count(kind)):
            if self._name(kind, index) == name:
                return index
        raise KeyError(name)

    def _new_name(self, kind, name):
        """Allocates a unique name in the assembly object's namespace."""
        names = {self._name(kind, i) for i in range(self._count(kind))}
        if name is None:
            index = len(names)
            name = f"{_PREFIX[kind]}-{index}"
            while name in names:
                index += 1
                name = f"{_PREFIX[kind]}-{index}"
        if not name or name in names:
            raise ValueError(f"Empty or duplicate assembly object name: {name}")
        return name

    def _pressure(self, index):
        """Reads the bound design tensor or the native model's pressure."""
        if index in self._pressure_tensors:
            return self._pressure_tensors[index]
        return torch.tensor(
            self._info(_PRESSURE, index).value, dtype=torch.float64, device="cpu"
        )

    def _set_pressure(self, index, value):
        """Writes a pressure value through the ABI and retains its design graph."""
        check(lib.torchfea_set_pressure(self._model.ptr, index, value.detach().item()))
        self._pressure_tensors[index] = value

    def _pressures(self):
        """Collects current load scalars in the order required by the C ABI."""
        values = [self._pressure(index) for index in range(self._count(_PRESSURE))]
        return (
            torch.stack(values)
            if values
            else torch.empty(0, dtype=torch.float64, device="cpu")
        )

    def add_load(self, load: Pressure, name: str | None = None) -> str:
        """Registers a pressure and returns its assembly name."""
        if not isinstance(load, Pressure):
            raise TypeError("The native kernel supports Pressure loads")
        if load._assembly is not None:
            raise ValueError("Pressure is already bound to an assembly")
        name = self._new_name(_PRESSURE, name)
        index = self._count(_PRESSURE)
        value = load.pressure
        check(
            lib.torchfea_add_pressure(
                self._model.ptr,
                load.instance_name.encode(),
                load.surface_set.encode(),
                value.detach().item(),
                name.encode(),
            )
        )
        self._pressure_tensors[index] = value
        load._assembly, load._index = self, index
        return name

    def get_load(self, name: str) -> Pressure:
        """Returns a pressure proxy for the registered native load."""
        index = self._index(_PRESSURE, name)
        info = self._info(_PRESSURE, index)
        load = Pressure(info.instance.decode(), info.set_name.decode(), info.value)
        load._assembly, load._index = self, index
        return load

    def add_boundary(self, boundary, name=None):
        """Registers a fixed node set and returns its assembly name."""
        if set(boundary.indexDoF) != {0, 1, 2}:
            raise ValueError("The C3D4 native boundary fixes all three translations")
        name = self._new_name(_BOUNDARY, name)
        check(
            lib.torchfea_add_named_boundary(
                self._model.ptr,
                boundary.instance_name.encode(),
                boundary.set_nodes_name.encode(),
                name.encode(),
            )
        )
        return name

    def get_boundary(self, name):
        """Reads a fixed boundary from the native assembly."""
        info = self._info(_BOUNDARY, self._index(_BOUNDARY, name))
        return Boundary_Condition(info.instance.decode(), info.set_name.decode())

    def add_reference_point(self, rp, name=None):
        """Registers a reference point and returns the name used by Couple."""
        name = self._new_name(_REFERENCE, name)
        index = ct.c_int32()
        x, y, z = rp.node
        check(
            lib.torchfea_add_named_reference(
                self._model.ptr, x, y, z, name.encode(), ct.byref(index)
            )
        )
        return name

    def get_reference_point(self, name):
        """Reads a reference position from the native assembly."""
        info = self._info(_REFERENCE, self._index(_REFERENCE, name))
        return ReferencePoint(tuple(info.location))

    def add_constraint(self, constraint, name=None):
        """Registers a rigid coupling and returns its assembly name."""
        name = self._new_name(_COUPLE, name)
        reference = self._index(_REFERENCE, constraint.rp_name)
        check(
            lib.torchfea_add_named_couple(
                self._model.ptr,
                constraint.instance_name.encode(),
                constraint.set_nodes_name.encode(),
                reference,
                name.encode(),
            )
        )
        return name

    def get_constraint(self, name):
        """Reads the node set and controlling reference point for a coupling."""
        info = self._info(_COUPLE, self._index(_COUPLE, name))
        return Couple(
            info.instance.decode(),
            info.set_name.decode(),
            self._name(_REFERENCE, info.reference),
        )
