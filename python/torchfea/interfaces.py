from __future__ import annotations

import inspect
from collections.abc import Callable, MutableSequence
from contextvars import ContextVar
from functools import cached_property
from typing import Any, ClassVar, Self
from weakref import WeakValueDictionary

from torchfea import _capi

from . import _records

_preserve_precision: ContextVar[bool] = ContextVar("preserve_precision", default=False)


class _IndexList(MutableSequence[int]):
    """List view forwarding edits of component indices to a native object field."""

    def __init__(
        self, fields: _capi.DefinitionFields, read: Callable, write: Callable
    ) -> None:
        """Bind the live sequence to its owner's declared accessors.

        Args:
            fields: Definition owning the selection.
            read: Getter for the selected indices.
            write: Setter for the selected indices.
        """
        self._fields: _capi.DefinitionFields = fields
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


class Serializable:
    """Serialize model definitions and reconstruct registered subclasses."""

    _live_wrappers: ClassVar[WeakValueDictionary[int, Serializable]] = (
        WeakValueDictionary()
    )
    """Python callback objects indexed by the identity of their native definition."""

    @cached_property
    def _child_wrappers(self) -> dict[Callable, Serializable | None]:
        """Retain callbacks on native child objects for the lifetime of their parent."""
        return {}

    @cached_property
    def _registry_wrappers(self) -> dict[Callable, dict[int, Serializable]]:
        """Retain callbacks on objects registered with this parent."""
        return {}

    @staticmethod
    def _wrap_fields(fields: _capi.DefinitionFields) -> Serializable:
        """Resolve the Python methods associated with a native definition.

        Args:
            fields: C++ object returned by a registry or child attribute.

        Returns:
            Live wrapper sharing that definition.
        """
        identity: int = fields.identity()
        obj = Serializable._live_wrappers.get(identity)
        if obj is None:
            kind: str = fields.class_name()
            cls = next(
                cls for cls in Serializable._subclasses.values() if cls.__name__ == kind
            )
            obj = cls.__new__(cls)
            vars(obj)["_fields_handle"] = fields
            Serializable._live_wrappers[identity] = obj
        return obj

    _subclasses: ClassVar[dict[str, type[Serializable]]] = {}
    """Registry of subclasses for factory method."""

    _subclass_source_code: ClassVar[dict[str, str]] = {}
    """Registry of subclass source code for debugging and reproducibility."""

    @property
    def _definition_fields(self) -> _capi.DefinitionFields:
        """Return native storage shared with the assembly registry.

        Returns:
            Native object retaining the current field values.
        """
        fields: _capi.DefinitionFields | None = self.__dict__.get("_fields_handle")
        if fields is None:
            fields = _capi.DefinitionFields(self._get_obj_name())
            self.__dict__["_fields_handle"] = fields
            self._live_wrappers[fields.identity()] = self
        return fields

    def _attribute_names(self) -> list[str]:
        """Enumerate Python and native fields used by serialization and design callbacks.

        Returns:
            Names of initialized attributes.
        """
        initialized = _records.attribute_names(self)
        record_fields, _, _ = _capi.archive_fields(
            self._get_obj_name(), initialized, *_records.class_options(type(self))
        )
        return list(dict.fromkeys((*initialized, *record_fields)))

    def __copy__(self) -> Self:
        """Shallow-copy a wrapper and its native field bindings.

        Returns:
            Independent wrapper sharing the original tensor values.
        """
        result: Self = _records.copy_binding(self)
        if "_fields_handle" in vars(self):
            fields = self._definition_fields.copy_fields()
            result.__dict__["_fields_handle"] = fields
            self._live_wrappers[fields.identity()] = result
        return result

    def __init_subclass__(cls) -> None:
        """Register subclasses in the class registry for factory method."""
        _records.register_class(cls)

    @classmethod
    def _get_source_code(cls) -> str:
        """
        Get the source code of this registered class.

        Uses ``inspect.getsource``, so the source file must be available.

        Returns:
            Source text for the class definition.
        """
        return inspect.getsource(cls)

    @property
    def serialized_attributes(self) -> list[str]:
        """
        Get the list of attributes to be serialized.

        Returns:
            List of attributes to be serialized.
        """
        return _capi.archive_fields(
            self._get_obj_name(),
            self._attribute_names(),
            *_records.class_options(type(self)),
        )[1]

    @classmethod
    def _get_obj_name(cls) -> str:
        """
        Get the name of the object's class, including the mro.

        Returns:
            Name of the object's class, including the mro.
        """

        return _records.class_name(cls)

    @staticmethod
    def _serialize_obj(obj: Any) -> tuple[Any, str]:
        """
        Helper function to serialize an object.

        Args:
            obj: Object being inspected or serialized.

        Returns:
            Serialized payload and class tag for reconstruction.
        """
        return _records.serialize_value(obj, _preserve_precision.get())

    def _definition_record(self) -> tuple[dict[str, Any], str]:
        """
        Copies persistent fields at working precision for native model snapshots.

        Returns:
            Definition record.
        """
        token: Any = _preserve_precision.set(True)
        try:
            return self._serialize()
        finally:
            _preserve_precision.reset(token)

    def _serialize(self) -> tuple[dict[str, Any], str]:
        """
        Serialize the object to a dictionary.

        Returns:
            The field records and the registered class name.
        """
        return _records.serialize(self, _preserve_precision.get())

    @staticmethod
    def _deserialize_obj(data: tuple) -> Any:
        """
        Helper function to deserialize an object.

        Args:
            data: Data to parse or restore in the current record.

        Returns:
            Deserialize obj.
        """
        return _records.deserialize_value(data)

    @classmethod
    def _deserialize(cls, data: tuple[dict, str]) -> Self:
        """
        Deserialize the object from a dictionary.

        Args:
            data: A dictionary containing the serialized attributes.

        Returns:
            An instance of this class with the requested state.
        """
        return _records.deserialize(cls, data)


Serializable._subclass_source_code["Serializable"] = inspect.getsource(Serializable)
