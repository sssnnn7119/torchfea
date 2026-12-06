from __future__ import annotations

import inspect
from contextvars import ContextVar
from typing import Any, ClassVar, Self

from torchfea import _native

from . import _records

_preserve_precision: ContextVar[bool] = ContextVar("preserve_precision", default=False)


class Serializable:
    """Serialize model definitions and reconstruct registered subclasses."""

    __slots__ = ()

    _archive_class: ClassVar[bool] = True
    """Include this class in the persistent type name used by native archives."""

    _subclasses: ClassVar[dict[str, type[Serializable]]] = {}
    """Registry of subclasses for factory method."""

    _subclass_source_code: ClassVar[dict[str, str]] = {}
    """Registry of subclass source code for debugging and reproducibility."""

    def _attribute_names(self) -> list[str]:
        """List host attributes available to the archive visitor.

        Returns:
            Names of fields initialized by this object.
        """
        return list(getattr(self, "__dict__", {}))

    def __init_subclass__(cls, *, archive: bool = True) -> None:
        """Register concrete archive types and preserve their portable class names.

        Args:
            archive: Whether this class contributes a name to the archive lineage.
        """
        cls._archive_class = archive
        if archive:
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
        return _native.archive_fields(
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
