"""Host object and buffer adapters for the native archive codec."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, MutableSequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from . import _native

if TYPE_CHECKING:
    from collections.abc import Callable

    from .interfaces import Serializable


def class_name(cls: type[Serializable], /) -> str:
    """Return the portable archive class tag.

    Args:
        cls: Wrapper class being registered or restored.

    Returns:
        Base-first dotted class name used in archives.
    """
    return ".".join(
        t.__name__
        for t in reversed(cls.__mro__)
        if t is not object and vars(t).get("_archive_class", True)
    )


def class_options(cls: type[Serializable]) -> tuple[list[str], list[str]]:
    """Read optional archive overrides declared by an application subclass.

    Args:
        cls: Registered Python wrapper type.

    Returns:
        Application-provided selection and exclusion overrides for the native codec.
    """
    return getattr(cls, "_serialized_attributes", []), [
        field
        for base in reversed(cls.__mro__)
        for field in vars(base).get("_serialized_attributes_exclude", ())
    ]


def register_class(cls: type[Serializable], /) -> None:
    """Register the Python constructor used to restore an archived model class.

    Args:
        cls: Wrapper class being registered.
    """
    tag = cls._get_obj_name()
    cls._subclasses[tag] = cls
    cls._subclass_source_code[tag] = cls._get_source_code()


class _RecordHost:
    """Adapt Python object access and allocation for a single native archive traversal.

    Attributes:
        values: Objects retained while C++ holds their call-local slot numbers.
        keys: Original Python mapping keys in traversal order.
        reading: Whether callbacks restore values from a saved record.
        full: Whether the archive requests independent, full-precision arrays.
    """

    def __init__(self, root: Any, reading: bool, full: bool) -> None:
        """Retain the inputs and any Python values created during this call.

        Args:
            root: Source value or tagged archive record.
            reading: Whether the visitor is restoring an archive.
            full: Copy NumPy arrays at working precision.
        """
        self.values: list[Any] = [root]
        self.keys: dict[int, tuple[Any, ...]] = {}
        self.reading: bool = reading
        self.full: bool = full

    def keep(self, value: Any) -> int:
        """Return a call-local reference to a Python value.

        Args:
            value: Host value supplied to the codec.

        Returns:
            Index in the call-local host table.
        """
        self.values.append(value)
        return len(self.values) - 1

    def describe(self, slot: int, root: bool) -> tuple[str, Any, list[int]]:
        """Expose the immediate children or native tensor of one host value.

        Args:
            slot: Call-local index of the source object.
            root: Apply the inherited codec to this root object.

        Returns:
            Value tag, immediate payload and child indices.
        """
        from .interfaces import Serializable

        item = self.values[slot]
        if self.reading:
            if not item:
                return "$ready", self.keep(None), []
            value, tag = item
            cls = Serializable._subclasses.get(tag)
            if cls is not None:
                if (
                    not root
                    and cls._deserialize.__func__
                    is not Serializable._deserialize.__func__
                ):
                    return "$ready", self.keep(cls._deserialize(item)), []
                return tag, (list(value), *class_options(cls)), []
            if tag == "Tensor":
                return tag, torch.from_numpy(value), []
        else:
            value = item
            if isinstance(value, Serializable):
                if not root and type(value)._serialize is not Serializable._serialize:
                    return "$ready", self.keep(value._serialize()), []
                cls = type(value)
                available = value._attribute_names()
                selected, excluded = class_options(cls)
                if cls.serialized_attributes is not Serializable.serialized_attributes:
                    selected = value.serialized_attributes
                return value._get_obj_name(), (available, selected, excluded), []
            if isinstance(value, torch.Tensor):
                return "Tensor", value, []
            if isinstance(value, Mapping):
                tag = "dict"
            elif isinstance(value, (tuple, list, MutableSequence)) and not isinstance(
                value, bytearray
            ):
                tag = "tuple" if isinstance(value, tuple) else "list"
            elif isinstance(value, (np.ndarray, int, float, str)) or value is None:
                tag = type(value).__name__
            else:
                raise TypeError(f"Cannot serialize object of type {type(value)!r}.")
        if tag == "dict":
            self.keys[slot] = tuple(value)
            return tag, None, [self.keep(value[key]) for key in self.keys[slot]]
        if tag in ("list", "tuple"):
            return tag, None, [self.keep(child) for child in value]
        return tag, None, []

    def fields(self, slot: int, names: list[str]) -> tuple[list[int], bool]:
        """Read the fields selected by C++, honoring application-defined value codecs.

        Args:
            slot: Call-local index of the source object.
            names: Field names selected by the native schema.

        Returns:
            Field slots and whether a custom codec already processed them.
        """
        from .interfaces import Serializable
        from .model.assembly import Assembly

        source = self.values[slot]
        if self.reading:
            record, tag = source
            codec = Serializable._subclasses[tag]._deserialize_obj
            custom = codec is not Serializable._deserialize_obj
            values = (record[name] for name in names)
        else:
            codec = source._serialize_obj
            custom = codec is not Serializable._serialize_obj
            members = _native.archive_native_members(source._get_obj_name())
            values = []
            for name in names:
                member = members.get(name)
                if isinstance(source, Assembly) and name in source._archive_namespaces:
                    values.append(
                        dict(source._registry(source._archive_namespaces[name]))
                    )
                elif member is None:
                    values.append(getattr(source, name))
                elif member:
                    values.append(source._definition_fields.get(member))
                else:
                    values.append(None)
        return [
            self.keep(codec(value) if custom else value) for value in values
        ], custom

    def build(
        self,
        slot: int,
        tag: str,
        names: list[str],
        children: list[int],
        tensor: torch.Tensor | None,
    ) -> int:
        """Allocate the host representation for a record assembled by the native visitor.

        Args:
            slot: Call-local index of the source object.
            tag: Class or value tag selected by the native visitor.
            names: Field names selected by the native schema.
            children: Slot numbers of the constructed child values.
            tensor: Native tensor carrying the requested dtype and storage.

        Returns:
            Slot owning the constructed host value.
        """
        from .interfaces import Serializable
        from .model.assembly import Assembly
        from .model.obj_base import _CoordinateObject

        source = self.values[slot]
        if tag in Serializable._subclasses:
            fields = {
                name: self.values[index] if index >= 0 else (None, "NoneType")
                for name, index in zip(names, children, strict=True)
            }
            if self.reading:
                cls = Serializable._subclasses[tag]
                value = cls() if issubclass(cls, Assembly) else cls.__new__(cls)
                members = _native.archive_native_members(tag)
                for name, child in fields.items():
                    if (
                        isinstance(value, Assembly)
                        and name in value._archive_namespaces
                    ):
                        value._registry(value._archive_namespaces[name]).replace(child)
                        for item in child.values():
                            if isinstance(item, _CoordinateObject):
                                item._assembly = value
                    elif name not in members:
                        setattr(value, name, child)
                    elif members[name]:
                        value._definition_fields.set(members[name], child)
                if isinstance(value, Assembly):
                    value._kernel.link_instance_parts()
            else:
                value = {key: item for key, item in fields.items() if item}
        elif tag == "dict":
            value = dict(
                zip(
                    self.keys.pop(slot),
                    (self.values[index] for index in children),
                    strict=True,
                )
            )
        elif tag in ("list", "tuple"):
            value = [self.values[index] for index in children]
        elif tag == "Tensor":
            value = tensor if self.reading else tensor.numpy()
        else:
            value = source[0] if self.reading else source
            if tag == "ndarray" and self.full and not self.reading:
                value = value.copy()
        return self.keep(value if self.reading else (value, tag))

    def callback(self, operation: int, args: tuple) -> Any:
        """Service the synchronous object access requested by the native archive codec.

        Args:
            operation: Operation requested by the C ABI visitor.
            args: Payload for the requested operation.

        Returns:
            Reply consumed synchronously by the native visitor.
        """
        if operation == 4:
            return self.describe(*args)
        if operation == 5:
            return self.fields(*args)
        if operation == 6:
            return self.build(*args)
        raise ValueError(f"Unknown archive operation {operation}")

    def run(self, root_object: bool) -> Any:
        """Return the value built by the C++ encoder or decoder.

        Args:
            root_object: Whether the inherited object codec handles the root.

        Returns:
            Root Python value produced by the native codec.
        """
        slot = _native.archive_traverse(
            self.reading, self.full, root_object, callback=self.callback
        )
        return self.values[slot]


def serialize_value(obj: Any, full_precision: bool, /) -> tuple[Any, str]:
    """Encode a host value through the native archive traversal.

    Args:
        obj: Source model object or value.
        full_precision: Retain the full precision of tensor and array fields.

    Returns:
        Encoded value paired with its type tag.
    """
    return _RecordHost(obj, False, full_precision).run(False)


def serialize(obj: Serializable, full_precision: bool, /) -> tuple[dict[str, Any], str]:
    """Build the inherited object record with the native persistence rules.

    Args:
        obj: Source model object or value.
        full_precision: Retain the full precision of tensor and array fields.

    Returns:
        Persistent field mapping and registered class name.
    """
    return _RecordHost(obj, False, full_precision).run(True)


def deserialize_value(data: tuple, /) -> Any:
    """Restore a tagged host value through the native archive traversal.

    Args:
        data: Tagged payload from an archive.

    Returns:
        Restored Python value.
    """
    return _RecordHost(data, True, False).run(False)


def deserialize[T: Serializable](cls: type[T], data: tuple[dict, str], /) -> T:
    """Restore a registered wrapper from an archive record.

    Args:
        cls: Class providing the registered wrapper constructors.
        data: Tagged payload from an archive.

    Returns:
        Restored wrapper of the archived class.
    """
    if data[1] not in cls._subclasses:
        raise ValueError(f"Unknown class name '{data[1]}' during deserialization.")
    return _RecordHost(data, True, False).run(True)


def write_document(value: Any, arrays: list[np.ndarray], archive: bool, /) -> str:
    """Lend Python values and NumPy buffers to the native archive document writer.

    Args:
        value: Root Python value.
        arrays: Receives contiguous little-endian buffers borrowed by the NPZ writer.
        archive: Enforce portable archive types when exporting host objects.

    Returns:
        UTF-8 JSON document generated by C++.
    """
    slots: list[Any] = [value]

    def keep(item: Any) -> int:
        """Retain a child until the synchronous writer returns.

        Args:
            item: Python child held for the duration of the native call.

        Returns:
            Index in the call-local host table.
        """
        slots.append(item)
        return len(slots) - 1

    def source(operation: int, slot: int) -> tuple[str, Any]:
        """Expose one Python value or buffer to the native document visitor.

        Args:
            operation: Operation requested by the C ABI visitor.
            slot: Call-local index of the source object.

        Returns:
            Host type and immediate payload for the document writer.
        """
        item = slots[slot]
        if archive and isinstance(item, np.generic):
            return "scalar", keep(np.asarray(item))
        tensor = isinstance(item, torch.Tensor)
        if tensor:
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            if archive and item.dtype.fields:
                raise TypeError(
                    "Structured NumPy dtypes are not supported in archive records"
                )
            if item.dtype.hasobject:
                if archive:
                    return "object_items", (
                        list(item.shape),
                        [keep(child) for child in item.flat],
                    )
                return "objects", (list(item.shape), keep(item.tolist()))
            storage = np.ascontiguousarray(item, dtype=item.dtype.newbyteorder("<"))
            arrays.append(storage)
            return ("tensor" if tensor and not archive else "array"), (
                len(arrays) - 1, storage.dtype.str, list(item.shape)
            )
        if isinstance(item, Mapping):
            return "map", [(keep(key), keep(child)) for key, child in item.items()]
        if isinstance(item, (list, tuple)):
            return ("list" if isinstance(item, list) else "tuple"), [
                keep(child) for child in item
            ]
        if isinstance(item, float) and not math.isfinite(item):
            return "float", repr(item)
        if item is None or isinstance(item, (int, float, str)):
            return "json", json.dumps(item, allow_nan=False)
        if archive:
            raise TypeError(f"Unsupported archive value {type(item)!r}")
        return "external", (
            f"{type(item).__module__}.{type(item).__qualname__}",
            repr(item),
        )

    return _native.archive_encode_document(callback=source)


def read_document(document: str, read: Callable[[int], object], /) -> Any:
    """Materialize the host values requested by the native document reader.

    Args:
        document: UTF-8 JSON read from a native archive.
        read: Borrows the numerical buffer at a validated index.

    Returns:
        Python value reconstructed from the archive.
    """
    slots: list[Any] = []

    def build(operation: int, request: tuple[str, Any]) -> int:
        """Allocate a Python container or an independently owned NumPy array.

        Args:
            operation: Operation requested by the C ABI visitor.
            request: Container or array construction arguments from the native reader.

        Returns:
            Slot owning the constructed host value.
        """
        kind, payload = request
        if kind == "map":
            entries = iter(payload)
            value = {
                slots[key]: slots[child]
                for key, child in zip(entries, entries, strict=True)
            }
        elif kind == "list":
            value = [slots[index] for index in payload]
        elif kind == "tuple":
            value = tuple(slots[index] for index in payload)
        elif kind == "json":
            value = json.loads(payload)
        elif kind == "float":
            value = float(payload)
        elif kind == "scalar":
            value = slots[payload][()]
        elif kind == "object_items":
            shape, children = payload
            value = np.empty(len(children), dtype=object)
            for i, child in enumerate(children):
                value[i] = slots[child]
            value = value.reshape(shape)
        elif kind == "array":
            index, code, shape = payload
            dtype = np.dtype(code)
            if dtype.hasobject or dtype.fields:
                raise ValueError(
                    "Object pointers cannot be decoded from a raw archive buffer"
                )
            size = dtype.itemsize * math.prod(shape)
            if size > sys.maxsize:
                raise ValueError("Invalid archive array shape")
            data = memoryview(read(index))
            if size != data.nbytes:
                raise ValueError("Invalid archive array shape or byte count")
            value = np.empty(shape, dtype=dtype)
            if size:
                value.ravel().view(np.uint8)[:] = np.frombuffer(data, np.uint8)
        else:
            raise ValueError(f"Unknown archive value {kind}")
        slots.append(value)
        return len(slots) - 1

    slot = _native.archive_decode_document(document, callback=build)
    return slots[slot]


def unpack(descriptor: Any, read: Callable[[int], object], /) -> Any:
    """Restore a parsed archive descriptor using the native document reader.

    Args:
        descriptor: Parsed document descriptor.
        read: Function borrowing an archive buffer by index.

    Returns:
        Restored Python value.
    """
    return read_document(json.dumps(descriptor, allow_nan=False), read)
