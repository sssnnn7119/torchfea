"""Python ownership and identity for editable C ABI model definitions."""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import ClassVar, Self
from weakref import WeakValueDictionary

from . import _native
from .interfaces import Serializable


class NativeBinding(Serializable, archive=False):
    """Retain a native definition and resolve live wrappers returned by the C ABI."""

    __slots__ = ("__weakref__", "_fields_handle")
    _fields_handle: _native.DefinitionFields
    """Owned native definition shared by this wrapper and its assembly."""

    _live_wrappers: ClassVar[WeakValueDictionary[int, NativeBinding]] = (
        WeakValueDictionary()
    )
    """Python callback objects indexed by the identity of their native definition."""

    @staticmethod
    def _wrap_fields(fields: _native.DefinitionFields) -> NativeBinding:
        """Resolve the Python methods associated with a native definition.

        Args:
            fields: C++ object returned by a registry or child attribute.

        Returns:
            Live wrapper sharing that definition.
        """
        identity: int = fields.identity()
        obj = NativeBinding._live_wrappers.get(identity)
        if obj is None:
            kind: str = fields.class_name()
            cls = NativeBinding._wrapper_types[kind]
            obj = cls.__new__(cls)
            obj._fields_handle = fields
            NativeBinding._live_wrappers[identity] = obj
        return obj

    @property
    def _definition_fields(self) -> _native.DefinitionFields:
        """Return native storage shared with the assembly registry.

        Returns:
            Native object retaining the current field values.
        """
        fields: _native.DefinitionFields | None = getattr(self, "_fields_handle", None)
        if fields is None:
            fields = _native.DefinitionFields(self._get_obj_name())
            self._fields_handle = fields
            self._live_wrappers[fields.identity()] = self
        return fields

    def __copy__(self) -> Self:
        """Shallow-copy a wrapper and its native field bindings.

        Returns:
            Independent wrapper sharing the original tensor values.
        """
        result = type(self).__new__(type(self))
        if hasattr(self, "__dict__"):
            vars(result).update(vars(self))
        if hasattr(self, "_fields_handle"):
            fields = self._definition_fields.copy_fields()
            result._fields_handle = fields
            self._live_wrappers[fields.identity()] = result
        return result

    _wrapper_types: ClassVar[dict[str, type[NativeBinding]]] = {}
    """Wrapper types keyed by the class name returned by C++."""

    def __init_subclass__(cls, *, archive: bool = True) -> None:
        """Register model wrappers for native object lookup and archive restoration.

        Args:
            archive: Whether the class represents a concrete archive type.
        """
        super().__init_subclass__(archive=archive)
        if archive:
            NativeBinding._wrapper_types[cls.__name__] = cls

    def _attribute_names(self) -> list[str]:
        """List initialized host and native fields available to the archive visitor.

        Returns:
            Field names in the live model definition.
        """
        names = super()._attribute_names()
        if hasattr(self, "_fields_handle"):
            names.extend(self._fields_handle.names())
        return names


class BindingOwner(NativeBinding, archive=False):
    """Retain Python callbacks on children of an editable native model object."""

    __slots__ = ()

    @cached_property
    def _child_wrappers(self) -> dict[Callable, NativeBinding | None]:
        """Retain callbacks on native child objects for the lifetime of their parent."""
        return {}

    @cached_property
    def _registry_wrappers(self) -> dict[Callable | str, dict[int, NativeBinding]]:
        """Retain callbacks on objects registered with this parent."""
        return {}

    def __copy__(self) -> Self:
        """Copy the parent wrapper with independent child and registry caches."""
        result = super().__copy__()
        for name in ("_child_wrappers", "_registry_wrappers"):
            if name in vars(self):
                vars(result)[name] = vars(self)[name].copy()
        return result

    def _attribute_names(self) -> list[str]:
        """Return model attributes eligible for archive traversal."""
        return [
            name
            for name in super()._attribute_names()
            if name not in ("_child_wrappers", "_registry_wrappers")
        ]
