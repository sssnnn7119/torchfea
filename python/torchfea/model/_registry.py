"""Mapping views over the C++ assembly definition."""

from __future__ import annotations

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSequence,
)
from typing import Any

import numpy as np
import torch

from torchfea import _native

from .._binding import BindingOwner, NativeBinding


class _IndexList(MutableSequence[int]):
    """List view forwarding edits of component indices to a native object field."""

    def __init__(
        self, fields: _native.DefinitionFields, read: Callable, write: Callable
    ) -> None:
        """Bind the live sequence to its owner's declared accessors.

        Args:
            fields: Definition owning the selection.
            read: Getter for the selected indices.
            write: Setter for the selected indices.
        """
        self._fields: _native.DefinitionFields = fields
        self._read: Callable = read
        self._write: Callable = write

    def __len__(self) -> int:
        """Return the number of selected components."""
        return len(self._read(self._fields))

    def __getitem__(self, index: int | slice) -> int | list[int]:
        """Read selected components.

        Args:
            index: Component index or slice.

        Returns:
            Selected index or indices.
        """
        return self._read(self._fields)[index]

    def __setitem__(self, index: int | slice, value: int | list[int]) -> None:
        """Replace selected entries.

        Args:
            index: Position or slice to update.
            value: Replacement component indices.
        """
        values = self._read(self._fields)
        values[index] = value
        self._write(self._fields, values)

    def __delitem__(self, index: int | slice) -> None:
        """Remove selected entries.

        Args:
            index: Position or slice to remove.
        """
        values = self._read(self._fields)
        del values[index]
        self._write(self._fields, values)

    def insert(self, index: int, value: int) -> None:
        """Insert a component.

        Args:
            index: Position in the selection.
            value: Component to insert.
        """
        values = self._read(self._fields)
        values.insert(index, value)
        self._write(self._fields, values)

    def __eq__(self, other: object) -> bool:
        """Compare the component selection with another list.

        Args:
            other: Selection to compare.

        Returns:
            Whether both selections contain the same ordered components.
        """
        return self._read(self._fields) == other


class Registry[Item: NativeBinding](MutableMapping[str, Item]):
    """Expose one native namespace while retaining the associated Python method wrappers."""

    _native: _native.DefinitionRegistry
    _bindings: dict[int, Item]

    def __init__(
        self,
        namespace: _native.DefinitionRegistry,
        bindings: dict[int, Item] | None = None,
        changed: Callable[[], None] | None = None,
    ) -> None:
        """Bind an assembly namespace.

        Args:
            namespace: Registry owned by the editable native assembly.
            bindings: Shared references to wrappers used for callbacks.
            changed: Invalidate a compiled assembly after a successful edit.
        """
        self._changed: Callable[[], None] | None = changed
        self._native = namespace
        self._bindings = {} if bindings is None else bindings
        """Live wrappers for callbacks and transient integration data, keyed by native identity."""

    def add(self, name: str | None, value: Item, prefix: str) -> str:
        """Register an object with the native definition.

        Args:
            name: Explicit name or None for automatic naming.
            value: Object providing the native fields and Python methods.
            prefix: Prefix for automatic names.

        Returns:
            Registered name.
        """
        fields: _native.DefinitionFields = value._definition_fields
        try:
            key: str = self._native.add(name, prefix, fields)
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        self._bindings[fields.identity()] = value
        if self._changed is not None:
            self._changed()
        return key

    def replace(self, values: Mapping[str, Item]) -> None:
        """Replace the native entries and retain the corresponding callback wrappers.

        Args:
            values: Registered objects in the requested insertion order.
        """
        self._replace(values, self._native.replace)

    def _replace(self, values: Mapping[str, Item], write: Callable) -> None:
        """Marshal a replacement and commit callback ownership after the C setter succeeds.

        Args:
            values: Objects keyed by registration name.
            write: Bound C setter on the owning assembly or registry.
        """
        entries = dict(values)
        fields = [item._definition_fields for item in entries.values()]
        bindings = {
            field.identity(): item
            for field, item in zip(fields, entries.values(), strict=True)
        }
        write(list(entries), fields)
        self._bindings.clear()
        self._bindings.update(bindings)
        if self._changed is not None:
            self._changed()

    def __getitem__(self, key: str) -> Item:
        """Return the wrapper for a named native definition.

        Args:
            key: Registered name.

        Returns:
            Registered object.
        """
        if key not in self:
            raise KeyError(key)
        fields = self._native.get(key)
        identity = fields.identity()
        if identity not in self._bindings:
            self._bindings[identity] = NativeBinding._wrap_fields(fields)
        return self._bindings[identity]

    def __setitem__(self, key: str, value: Item) -> None:
        """Replace a named registration.

        Args:
            key: Registered name.
            value: Object to register.
        """
        if key not in self:
            self.add(key, value, type(value).__name__)
            return
        replacement = dict(self)
        del replacement[key]
        replacement[key] = value
        self.replace(replacement)

    def __delitem__(self, key: str) -> None:
        """Remove a native registration and release its wrapper.

        Args:
            key: Registered name.
        """
        obj: Item = self[key]
        identity: int = obj._definition_fields.identity()
        if self._native.erase(key):
            del self._bindings[identity]
        if self._changed is not None:
            self._changed()

    def __contains__(self, key: object) -> bool:
        """Check whether a name belongs to this namespace.

        Args:
            key: Candidate name.

        Returns:
            Whether the native registry contains the name.
        """
        return isinstance(key, str) and self._native.contains(key)

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over names in registration order.

        Returns:
            Iterator over registered names.
        """
        return iter(self._native.names())

    def __len__(self) -> int:
        """Return the number of registrations.

        Returns:
            Native object count.
        """
        return self._native.size()


def registry_view(
    owner: BindingOwner,
    getter: Callable,
    native: _native.DefinitionRegistry,
    changed: Callable[[], None] | None = None,
) -> Registry:
    """Expose a native namespace and retain its application-defined callback wrappers.

    Args:
        owner: Wrapper owning the namespace.
        getter: Declared accessor identifying the callback cache.
        native: Registry returned by the C++ parent.
        changed: Optional notification for a successful edit.

    Returns:
        A live mutable mapping sharing the native registry.
    """
    bindings = owner._registry_wrappers.setdefault(getter, {})
    return Registry(native, bindings, changed)


class IndexSets(MutableMapping[str, np.ndarray]):
    """NumPy views of node or element sets retained by a native part definition."""

    def __init__(self, fields: _native.DefinitionFields) -> None:
        """Bind the live set view to the parent definition.

        Args:
            fields: Parent definition retaining the named sets.
        """
        self._fields: _native.DefinitionFields = fields

    def __getitem__(self, key: str) -> np.ndarray:
        """Read a named index set.

        Args:
            key: Set name.

        Returns:
            Writable NumPy view of the native index tensor.
        """
        try:
            return self._read(self._fields, key).numpy()
        except (IndexError, RuntimeError) as error:
            raise KeyError(key) from error

    def __setitem__(self, key: str, rows: np.ndarray) -> None:
        """Replace one index set.

        Args:
            key: Set name.
            rows: Local indices.
        """
        self._write(
            self._fields, key, torch.as_tensor(np.ascontiguousarray(rows), device="cpu")
        )

    def __delitem__(self, key: str) -> None:
        """Delete a set.

        Args:
            key: Set name.
        """
        if key not in self:
            raise KeyError(key)
        self._erase(self._fields, key)

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over set names."""
        return iter(self._names(self._fields))

    def __len__(self) -> int:
        """Return the number of registered sets."""
        return len(self._names(self._fields))


class NodeSets(IndexSets):
    """Edit set_nodes through the declared part accessors."""

    _read = staticmethod(_native.part_get_node_set)
    _write = staticmethod(_native.part_set_node_set)
    _names = staticmethod(_native.part_list_node_set_names)
    _erase = staticmethod(_native.part_erase_node_set)


class ElementSets(IndexSets):
    """Edit set_elements through the declared part accessors."""

    _read = staticmethod(_native.part_get_element_set)
    _write = staticmethod(_native.part_set_element_set)
    _names = staticmethod(_native.part_list_element_set_names)
    _erase = staticmethod(_native.part_erase_element_set)


class MaterialRows(IndexSets):
    """Edit material_element_indices through the declared base_element accessors."""

    _read = staticmethod(_native.base_element_get_material_rows)
    _write = staticmethod(_native.base_element_set_material_rows)
    _names = staticmethod(_native.base_element_list_material_rows_names)
    _erase = staticmethod(_native.base_element_erase_material_rows)


class Midpoints(MutableMapping[tuple[int, int], int]):
    """Writable view over the directed edge indices held by a native part."""

    _fields: _native.DefinitionFields

    def __init__(self, fields: _native.DefinitionFields) -> None:
        """Bind the native part owning these edges.

        Args:
            fields: Native part fields.
        """
        self._fields = fields

    def __getitem__(self, edge: tuple[int, int]) -> int:
        """Look up the node on a directed edge.

        Args:
            edge: Start and end node indices.

        Returns:
            Midpoint node index.
        """
        node: int | None = _native.part_get_midpoint(self._fields, edge)
        if node is None:
            raise KeyError(edge)
        return node

    def __setitem__(self, edge: tuple[int, int], node: int) -> None:
        """Assign a midpoint to an edge.

        Args:
            edge: Directed node pair.
            node: Midpoint node index.
        """
        _native.part_set_midpoint(self._fields, edge, node)

    def __delitem__(self, edge: tuple[int, int]) -> None:
        """Remove a directed edge.

        Args:
            edge: Directed node pair.
        """
        try:
            _native.part_set_midpoint(self._fields, edge, None)
        except IndexError as error:
            raise KeyError(edge) from error

    def __iter__(self) -> Iterator[tuple[int, int]]:
        """Iterate over native directed edges."""
        return iter(_native.part_list_midpoints(self._fields))

    def __len__(self) -> int:
        """Return the number of directed edges."""
        return len(_native.part_list_midpoints(self._fields))


class FaceRows(MutableSequence[tuple[np.ndarray, int]]):
    """Mutable sequence of element labels and side numbers for a native surface."""

    _name: str
    _fields: _native.DefinitionFields

    def __init__(self, fields: _native.DefinitionFields, name: str) -> None:
        """Bind one surface selection.

        Args:
            fields: Native surface definition.
            name: Registered surface name.
        """
        self._fields = fields
        self._name = name

    def __len__(self) -> int:
        """Return the number of face selections."""
        return len(_native.surfaces_get_face(self._fields, self._name))

    def __iter__(self) -> Iterator[tuple[np.ndarray, int]]:
        """Lend NumPy views of the native element-label tensors."""
        return (
            (rows.numpy(), side)
            for rows, side in _native.surfaces_get_face(self._fields, self._name)
        )

    def __getitem__(self, index: int | slice) -> Any:
        """Read a face selection or slice.

        Args:
            index: Position or slice in the surface.
        Returns:
            Selected label arrays and side numbers.
        """
        return list(self)[index]

    def __setitem__(self, index: int | slice, value: Any) -> None:
        """Update face selections.

        Args:
            index: Position or slice in the surface.
            value: Replacement selection or sequence.
        """
        rows = list(self)
        rows[index] = value
        FaceSets(self._fields)[self._name] = rows

    def __delitem__(self, index: int | slice) -> None:
        """Remove face selections.

        Args:
            index: Position or slice in the surface.
        """
        rows = _native.surfaces_get_face(self._fields, self._name)
        del rows[index]
        _native.surfaces_set_face(self._fields, self._name, rows)

    def insert(self, index: int, value: tuple[np.ndarray, int]) -> None:
        """Insert an oriented group of faces.

        Args:
            index: Insertion position.
            value: Element labels and side number.
        """
        rows = _native.surfaces_get_face(self._fields, self._name)
        rows.insert(index, (torch.as_tensor(value[0], device="cpu"), value[1]))
        _native.surfaces_set_face(self._fields, self._name, rows)


class FaceSets(MutableMapping[str, FaceRows]):
    """Mapping of oriented face selections owned by a native surface definition."""

    _fields: _native.DefinitionFields

    def __init__(self, fields: _native.DefinitionFields) -> None:
        """Bind the owner of the face selections.

        Args:
            fields: Native surface definition.
        """
        self._fields = fields

    def __getitem__(self, key: str) -> FaceRows:
        """Return a writable named selection.

        Args:
            key: Surface name.
        Returns:
            Native face sequence.
        """
        if key not in _native.surfaces_list_names(self._fields):
            raise KeyError(key)
        return FaceRows(self._fields, key)

    def __setitem__(self, key: str, faces: Iterable[tuple[np.ndarray, int]]) -> None:
        """Replace the selected faces.

        Args:
            key: Surface name.
            faces: Element label arrays and side numbers.
        """
        _native.surfaces_set_face(
            self._fields,
            key,
            [
                (torch.as_tensor(np.ascontiguousarray(rows), device="cpu"), side)
                for rows, side in faces
            ],
        )

    def __delitem__(self, key: str) -> None:
        """Delete a registered surface.

        Args:
            key: Surface name.
        """
        try:
            _native.surfaces_erase(self._fields, key)
        except IndexError as error:
            raise KeyError(key) from error

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered surface names."""
        return iter(_native.surfaces_list_names(self._fields))

    def __len__(self) -> int:
        """Return the number of named surfaces."""
        return len(_native.surfaces_list_names(self._fields))


def _index_tensors(tables: Mapping[str, np.ndarray], /) -> dict[str, torch.Tensor]:
    """Borrow contiguous integer arrays for a native mesh table setter.

    Args:
        tables: Named arrays of local indices.

    Returns:
        CPU tensor views keyed by set name.
    """
    return {
        name: torch.from_numpy(np.ascontiguousarray(rows))
        for name, rows in tables.items()
    }
