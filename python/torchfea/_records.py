"""Python object protocols used at the public C ABI boundary."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Mapping, MutableMapping, MutableSequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from . import _capi

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyvista import PolyData

    from .inp import FEA_INP, InpRecord, Nodes
    from .interfaces import Serializable


def runtime_fields(obj: object, omit: tuple[str, ...], /) -> dict[str, Any]:
    """Export Python result fields.

    Args:
        obj: Python object whose fields are being visited.
        omit: Field names to exclude.

    Returns:
        Mapping of exported runtime fields.
    """
    return {k: v for k, v in vars(obj).items() if k not in omit}


def copy_binding[T](obj: T, /) -> T:
    """Copy wrapper state.

    Args:
        obj: Python object whose fields are being visited.

    Returns:
        Shallow copy with independent wrapper caches.
    """
    result = type(obj).__new__(type(obj))
    vars(result).update(vars(obj))
    if hasattr(obj, "_assembly"):
        result._assembly = obj._assembly
    for name in ("_child_wrappers", "_registry_wrappers"):
        if name in vars(obj):
            vars(result)[name] = vars(obj)[name].copy()
    return result


def class_name(cls: type[Serializable], /) -> str:
    """Return the portable archive class tag.

    Args:
        cls: Wrapper class being registered or restored.

    Returns:
        Base-first dotted class name used in archives.
    """
    return ".".join(t.__name__ for t in reversed(cls.__mro__) if t is not object)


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


def attribute_names(obj: Serializable, /) -> list[str]:
    """Expose initialized host and native fields to the native record visitor.

    Args:
        obj: Wrapper being inspected.

    Returns:
        Initialized fields, including native child namespaces.
    """
    internal = {"_fields_handle", "_child_wrappers", "_registry_wrappers"}
    names = [key for key in vars(obj) if key not in internal]
    if hasattr(obj, "_assembly") and "_assembly" not in names:
        names.append("_assembly")
    if "_fields_handle" in vars(obj):
        names.extend(obj._fields_handle.names())
    return names


class _RecordHost:
    """Adapt Python object access and allocation for a single native archive traversal.

    Attributes:
        values: Objects retained while C++ holds their call-local slot numbers.
        keys: Original Python mapping keys in traversal order.
        reading: Whether callbacks restore values from a saved record.
        full: Whether the archive requests independent, full-precision arrays.
        target: Optional preinitialized native wrapper receiving the restored fields.
    """

    def __init__(
        self, root: Any, reading: bool, full: bool, target: Serializable | None = None
    ) -> None:
        """Retain the inputs and any Python values created during this call.

        Args:
            root: Source value or tagged archive record.
            reading: Whether the visitor is restoring an archive.
            full: Copy NumPy arrays at working precision.
            target: Already initialized wrapper for restoration into a live native registry.
        """
        self.values: list[Any] = [root]
        self.keys: dict[int, tuple[Any, ...]] = {}
        self.reading: bool = reading
        self.full: bool = full
        self.target: Serializable | None = target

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
                available = (
                    attribute_names(value)
                    if cls._attribute_names is Serializable._attribute_names
                    else value._attribute_names()
                )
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

        source = self.values[slot]
        if self.reading:
            record, tag = source
            codec = Serializable._subclasses[tag]._deserialize_obj
            custom = codec is not Serializable._deserialize_obj
            values = (record[name] for name in names)
        else:
            codec = source._serialize_obj
            custom = codec is not Serializable._serialize_obj
            values = (getattr(source, name) for name in names)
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

        source = self.values[slot]
        if tag in Serializable._subclasses:
            fields = {
                name: self.values[index] if index >= 0 else (None, "NoneType")
                for name, index in zip(names, children, strict=True)
            }
            if self.reading:
                cls = Serializable._subclasses[tag]
                value = (
                    self.target
                    if slot == 0 and self.target is not None
                    else cls.__new__(cls)
                )
                for name, child in fields.items():
                    setattr(value, name, child)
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
        slot = _capi.archive_traverse(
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


def deserialize[T: Serializable](
    cls: type[T], data: tuple[dict, str], target: T | None = None, /
) -> T:
    """Restore a registered wrapper, optionally populating an initialized native definition.

    Args:
        cls: Class providing the registered wrapper constructors.
        data: Tagged payload from an archive.
        target: Optional initialized instance receiving the field values.

    Returns:
        Restored wrapper of the archived class.
    """
    if data[1] not in cls._subclasses:
        raise ValueError(f"Unknown class name '{data[1]}' during deserialization.")
    return _RecordHost(data, True, False, target).run(True)


def detach_graph(obj: object, visited: set[int] | None, /) -> None:
    """Detach tensors reachable through live callback objects.

    Args:
        obj: Python object whose fields are being visited.
        visited: Object identities already visited during this traversal.
    """
    from .interfaces import Serializable

    seen = set() if visited is None else visited
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (MutableMapping, list)):
        for k in list(obj) if isinstance(obj, MutableMapping) else range(len(obj)):
            v = obj[k]
            if isinstance(v, torch.Tensor):
                obj[k] = v.detach()
            else:
                detach_graph(v, seen)
    elif isinstance(obj, tuple):
        for v in obj:
            detach_graph(v, seen)
    elif hasattr(obj, "__dict__"):
        for k in (
            obj._attribute_names() if isinstance(obj, Serializable) else list(vars(obj))
        ):
            v = getattr(obj, k, None)
            if isinstance(v, torch.Tensor):
                setattr(obj, k, v.detach())
            else:
                detach_graph(v, seen)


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
        if isinstance(item, torch.Tensor):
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
            return "array", (len(arrays) - 1, storage.dtype.str, list(item.shape))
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

    return _capi.archive_encode_document(callback=source)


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

    slot = _capi.archive_decode_document(document, callback=build)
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


def inp_fields(obj: Any, /) -> Any:
    """Project editable INP record fields.

    Args:
        obj: Python object whose fields are being visited.

    Returns:
        Portable fields in constructor order.
    """
    if isinstance(obj, str):
        try:
            obj.encode()
        except UnicodeEncodeError:
            return {"bytes": list(obj.encode("utf-8", "surrogateescape"))}
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"float": str(obj)}
    if isinstance(obj, np.ndarray):
        return inp_fields(obj.tolist())
    if isinstance(obj, np.generic):
        return inp_fields(obj.item())
    if isinstance(obj, (tuple, list)):
        return [inp_fields(v) for v in obj]
    if isinstance(obj, dict):
        return {k: inp_fields(v) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj):
        return [
            inp_fields(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.init
        ]
    if obj is None or isinstance(obj, (int, float, str)):
        return obj
    raise TypeError(f"Unsupported INP field {type(obj)!r}")


def inp_nodes(blocks: Sequence[Nodes], /) -> np.ndarray:
    """Project labeled INP nodes.

    Args:
        blocks: Node records in source order.

    Returns:
        Array of zero-based labels and their coordinates.
    """
    rows = [np.column_stack((b.labels - 1, b.coordinates)) for b in blocks]
    return np.concatenate(rows) if rows else np.empty((0, 4))


def append_inp_line(
    doc: FEA_INP, line: str, classification: Sequence[str], raw: type[InpRecord], /
) -> None:
    """Append a classified input line.

    Args:
        doc: Editable input document.
        line: Input text including its line ending.
        classification: Kind and keyword returned by the native parser.
        raw: Wrapper type for unparsed records.
    """
    kind, keyword = classification
    if kind == "keyword":
        doc.records.append(raw(keyword, line))
    elif not doc.records:
        doc.preamble += line
    elif isinstance(doc.records[-1], raw):
        doc.records[-1].text += line
    elif kind == "comment":
        doc.records.append(raw("COMMENT", line))
    else:
        raise TypeError("Data lines must follow a keyword record.")


def refresh_inp(doc: FEA_INP, raw: type[InpRecord], parser: Callable, /) -> None:
    """Refresh editable input records.

    Args:
        doc: Editable input document.
        raw: Wrapper type for unparsed records.
        parser: Native document reader.
    """
    records = []
    for r in doc.records:
        if isinstance(r, raw) and r.keyword_name != "COMMENT":
            parsed = parser(r.text.encode("utf-8", "surrogateescape"))[1]
            if parsed:
                records.extend(parsed)
                continue
        records.append(r)
    doc.records = records
    doc._rebuild_views()


def find_records(records: Sequence[InpRecord], keyword: str, /) -> list[InpRecord]:
    """Find typed INP records.

    Args:
        records: Records in document order.
        keyword: Abaqus keyword to select.

    Returns:
        Matching records in input order.
    """
    return [r for r in records if r.keyword == keyword.upper()]


def document_text(document: FEA_INP, /) -> str:
    """Render editable records.

    Args:
        document: Editable input document.

    Returns:
        Rendered input deck including the preamble.
    """
    return document.preamble + "".join(r.to_text() for r in document.records)


def legacy_result(
    archive: Any, read: Callable[[str], Any], dynamic: bool, /
) -> dict[str, Any]:
    """Restore legacy result fields.

    Args:
        archive: Enforce portable archive encoding.
        read: Callback that reads an archive field or buffer.
        dynamic: Read the fields of a dynamic result.

    Returns:
        Restored fields for the legacy result wrapper.
    """
    fields = {
        k: str(archive[k].item())
        for k in (("model_hash",) if dynamic else ("model_hash", "compatibility_hash"))
        if k in archive.files
    }
    if dynamic:
        fields.update({k: archive[k] for k in ("GC_list", "GV_list", "GA_list")})
        fields.update(
            time_list=archive["time_list"].tolist(), load_params=read("load_params")
        )
    elif "work_conditions" in archive.files:
        fields.update(
            GC=archive["GC"],
            work_conditions=read("work_conditions"),
            converged=bool(archive["converged"].item()),
        )
    else:
        if "assembly_work_conditions" in archive.files:
            fields["work_conditions"] = read("assembly_work_conditions")
        return fields
    fields.update(
        time_items=read("time_items"), total_time=float(archive["total_time"])
    )
    return fields


def modify_coordinates(
    fields: _capi.DefinitionFields, coordinates: list[torch.Tensor], /
) -> list[torch.Tensor]:
    """Apply a native coordinate projection.

    Args:
        fields: Fields owned by the model or archive.
        coordinates: Per-instance coordinate fields.

    Returns:
        The updated per-instance coordinates.
    """
    index, field = _capi.condition_coordinate(fields, coordinates)
    coordinates[index] = field
    return coordinates


def modify_masks(
    fields: _capi.DefinitionFields, masks: list[np.ndarray], /
) -> list[np.ndarray]:
    """Apply native DOF masks.

    Args:
        fields: Fields owned by the model or archive.
        masks: Mutable per-instance degree-of-freedom masks.

    Returns:
        The updated per-instance masks.
    """
    _capi.condition_masks(
        fields,
        [m if isinstance(m, torch.Tensor) else torch.from_numpy(m) for m in masks],
    )
    return masks


def index_tensors(tables: Mapping[str, np.ndarray], /) -> dict[str, torch.Tensor]:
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


def replace_midpoints(
    fields: _capi.DefinitionFields, mapping: Mapping[tuple[int, int], int], /
) -> None:
    """Replace the directed edge-to-midpoint mapping.

    Args:
        fields: Fields owned by the model or archive.
        mapping: Directed edges and their midpoint indices.
    """
    _capi.part_replace_midpoints(
        fields,
        torch.from_numpy(
            np.asarray(
                [(*edge, n) for edge, n in mapping.items()], dtype=np.int64
            ).reshape(-1, 3)
        ),
    )


def extract_part_surfaces(
    part: Serializable, name: str, factory: Callable, /
) -> list[Any]:
    """Wrap the native integration faces for a named surface.

    Args:
        part: Part defining the local mesh.
        name: Name of the field or registered selection.
        factory: Constructor for editable wrappers.

    Returns:
        Integration faces wrapped by the supplied factory.
    """
    if name not in part.surfaces:
        raise KeyError(name)
    return [
        factory(cells)
        for cells in _capi.part_get_named_surface(part._definition_fields, name)
    ]


def surface_triangles(surfaces: Serializable, name: str, /) -> torch.Tensor:
    """Collect triangles from the named integration surface.

    Args:
        surfaces: Registered integration surfaces.
        name: Name of the field or registered selection.

    Returns:
        Triangle connectivity in surface order.
    """
    faces = surfaces.get_elements(name)
    if not faces:
        raise ValueError(f"Surface set '{name}' not found in the model.")
    return torch.cat([face.trimesh for face in faces])


def part_mesh_view(
    obj: Serializable,
    name: str | None,
    coordinates: list[torch.Tensor] | None,
    placed: bool,
    /,
) -> PolyData:
    """Build a placed or local PyVista mesh.

    Args:
        obj: Python object whose fields are being visited.
        name: Name of the field or registered selection.
        coordinates: Per-instance coordinate fields.
        placed: Use instance coordinates and orientation.

    Returns:
        PyVista surface in the requested coordinate system.
    """
    from pyvista import PolyData

    if name is None:
        name = getattr(obj, "exterior_surface", "extern")
    if placed and name == "":
        return PolyData()
    nodes = obj.nodes.detach()
    if coordinates is not None:
        nodes = nodes + coordinates[obj._RGC_index].detach()
    return PolyData.from_regular_faces(
        nodes.cpu().numpy(), obj.surfaces.get_trimesh(name).cpu().numpy()
    )


def part_export_fields(part: Serializable, name: str, /) -> list[Any]:
    """Collect live mesh tables for the C ABI Abaqus writer.

    Args:
        part: Part defining the local mesh.
        name: Name of the field or registered selection.

    Returns:
        Mesh tables consumed by the native Abaqus writer.
    """
    blocks = [
        [type(b).__name__, b._elems_index.tolist(), b._elems.tolist()]
        for b in part.elems.values()
    ]
    surfaces = [
        [key, [(ids.reshape(-1).tolist(), side) for ids, side in part.surfaces[key]]]
        for key in part.surfaces
    ]
    return [
        name,
        part.nodes.tolist(),
        blocks,
        list(part.set_nodes.items()),
        list(part.set_elements.items()),
        surfaces,
    ]


def initialize_assembly(obj: Serializable, /) -> None:
    """Initialize registered assembly objects.

    Args:
        obj: Python object whose fields are being visited.
    """
    for part in obj._parts.values():
        part.initialize()
    obj._compile()
    obj._definition.initialize_layout()
    for group in (obj._loads, obj._constraints, obj._boundarys):
        for item in group.values():
            if item.enabled is not False:
                item.initialize(obj)
    active = [
        (name, c) for name, c in obj._constraints.items() if c.enabled is not False
    ]
    obj._definition.plan_constraints(
        [name for name, c in active],
        [torch.as_tensor(c.get_input_dofs()) for name, c in active],
        [torch.as_tensor(c.get_output_dofs()) for name, c in active],
    )
    obj._initial_coordinates = obj._RGC2GC(obj._RGC)


def initialize_mass(obj: Serializable, /) -> None:
    """Assemble the placed mass contributions.

    Args:
        obj: Python object whose fields are being visited.
    """
    instances = list(obj._placed_instances().values())
    entries = [
        i.part.get_mass_matrix(i.rotation_matrix) if i.enabled is not False else ()
        for i in instances
    ]
    obj._mass_matrix_indices, obj._mass_matrix_values = _capi.collect_entries(
        entries, [i.nodes.numel() for i in instances]
    )


def initialize_part(part: Serializable, /) -> None:
    """Initialize registered blocks and surfaces.

    Args:
        part: Part defining the local mesh.
    """
    for block in part.elems.values():
        block.initialize(part.nodes)
    part.surfaces.initialize(part)


def initialize_surfaces(surfaces: Serializable, part: Serializable, /) -> None:
    """Initialize integration face wrappers.

    Args:
        surfaces: Registered integration surfaces.
        part: Part defining the local mesh.
    """
    cache = {k: part.extract_surfaces(k) for k in surfaces}
    for faces in cache.values():
        for face in faces:
            face.initialize(part)
    surfaces._surface_elements = cache
    surfaces._initialized = any(cache.values())


def initialize_solid(block: Serializable, nodes: torch.Tensor, /) -> None:
    """Initialize geometry and scatter indices for a solid.

    Args:
        block: Solid element block supplying geometry and material callbacks.
        nodes: Reference nodal coordinates.
    """
    (
        block.shape_function_d0_gaussian,
        block.shape_function_d1_gaussian,
        block.shape_function_d2_gaussian,
        block.gaussian_weight,
        block._dNW,
    ) = _capi.solid_geometry(
        nodes,
        block._elems,
        block.gaussian_coordinates.to(nodes),
        [s.to(nodes) for s in block.shape_function],
        block.gaussian_weight_ref.to(nodes),
    )
    block._indices_force, block._indices_matrix, block._index_matrix_coalesce = (
        _capi.cell_indices(block._elems)
    )


def initialize_surface(face: Serializable, part: Serializable, /) -> None:
    """Initialize reference integration data for a face.

    Args:
        face: Surface element to initialize.
        part: Part defining the local mesh.
    """
    face._part = part
    coeff, local, face.gaussian_weight, _ = _capi.cell_data(
        part.nodes, type(face).__name__
    )
    face.num_nodes_per_elem = coeff.shape[0]
    face._num_gaussian = len(local)
    face.shape_function = _capi.cell_coefficients(coeff, 2)[:2]
    values, gradients, _ = face.evaluate_shape_functions(local)
    face.shape_function_gaussian = [values, gradients]
    face.det_Jacobian = _capi.surface_jacobian(part.nodes, face._elems, gradients)


def solid_material_response(
    block: Serializable, displacement: torch.Tensor, energy: bool, /
) -> Any:
    """Evaluate registered constitutive laws.

    Args:
        block: Solid element block supplying geometry and material callbacks.
        displacement: Nodal displacement field.
        energy: Request energy density or the stress and tangent pair.

    Returns:
        Energy density or the first Piola stress and analytic tangent.
    """

    def evaluate(operation: int, request: tuple[str, list[torch.Tensor]]) -> Any:
        """Call the registered material with its selected deformation fields."""
        name, fields = request
        material = block.materials[name]
        if energy:
            return material.strain_energy_density_C3(F=fields[0])
        return material.material_Constitutive_C3(
            **dict(zip(("F", "J", "Jneg", "invF", "I1"), fields, strict=True))
        )

    response = _capi.material_response(
        *block._definition_fields.material_contributions(),
        block.get_deformation_gradient(displacement),
        energy,
        callback=evaluate,
    )
    return response[0] if energy else tuple(response)


def solid_stiffness(
    block: Serializable,
    field: torch.Tensor,
    rotation: torch.Tensor | None,
    force_only: bool,
    /,
) -> tuple[torch.Tensor, ...]:
    """Evaluate indexed element force and analytic tangent.

    Args:
        block: Solid element block supplying geometry and material callbacks.
        field: Nodal field in mesh order.
        rotation: Optional instance rotation matrix.
        force_only: Compute only the indexed force entries.

    Returns:
        Force index/value pair, followed by the tangent pair when requested.
    """
    return tuple(
        _capi.solid_stiffness(
            field,
            rotation,
            force_only,
            block.shape_function_d1_gaussian,
            block._dNW,
            block._index_matrix_coalesce,
            block._indices_force,
            block._indices_matrix,
            callback=lambda operation, local: block.components_Solid(local),
        )
    )


def part_response(
    part: Serializable,
    rgc: torch.Tensor | None,
    rotation: torch.Tensor | None,
    mode: str,
    /,
) -> Any:
    """Collect element energy or COO fields.

    Args:
        part: Part defining the local mesh.
        rgc: Redundant coordinates at the requested configuration.
        rotation: Optional instance rotation matrix.
        mode: Requested response type.

    Returns:
        Energy or assembled index/value pairs in local coordinates.
    """
    entries = []
    for b in part.elems.values():
        if mode == "energy":
            entry = b.potential_Energy(rgc, rotation_matrix=rotation)
        elif mode == "mass":
            entry = b.get_mass_matrix(rotation_matrix=rotation)
        else:
            entry = (
                b.structural_Force(rgc, rotation_matrix=rotation, if_onlyforce=True)
                if mode == "force"
                else b.structural_Force(rgc, rotation_matrix=rotation)
            )
        entries.append(entry)
    return (
        _capi.part_energy(rgc, entries)
        if mode == "energy"
        else tuple(_capi.collect_entries(entries, []))
    )


def instance_response(
    instance: Serializable, rgc: list[torch.Tensor] | None, mode: str, /
) -> Any:
    """Collect placed element energy or COO fields.

    Args:
        instance: Placed part in the assembly.
        rgc: Redundant coordinates at the requested configuration.
        mode: Requested response type.

    Returns:
        Energy or indexed contributions in assembly coordinates.
    """
    part = instance.part
    kw = {"rotation_matrix": instance.rotation_matrix}
    if mode == "mass":
        result = part.get_mass_matrix(**kw)
    else:
        local = rgc[instance._RGC_index]
        if mode == "energy":
            return part.potential_energy(local, **kw)
        result = (
            part.structural_force(local, **kw)
            if mode == "force"
            else part.structural_stiffness(local, **kw)
        )
    return tuple(
        v if i % 2 else v + instance._index_start for i, v in enumerate(result)
    )


def refine_part(part: Serializable, field: torch.Tensor, /) -> torch.Tensor:
    """Apply the part refinement hooks.

    Args:
        part: Part defining the local mesh.
        field: Nodal field in mesh order.

    Returns:
        Refined nodal field.
    """
    for b in part.elems.values():
        field = b.refine_RGC(field, part.nodes)
    return field


def instance_fields[T](
    instance: Serializable, fields: list[T], mask: bool, /
) -> list[T]:
    """Update a placed field or DOF mask list.

    Args:
        instance: Placed part in the assembly.
        fields: Fields owned by the model or archive.
        mask: Apply the degree-of-freedom selection hooks.

    Returns:
        Per-instance fields after applying the registered hooks.
    """
    i = instance._RGC_index
    if mask:
        for b in instance.part.elems.values():
            fields[i] = b.set_required_DoFs(fields[i])
    else:
        fields[i] = instance.part.refine_RGC(fields[i])
    return fields


def merge_part_blocks(
    part: Serializable, names: list[str], key: str, factory: Callable, /
) -> None:
    """Merge element definitions.

    Args:
        part: Part defining the local mesh.
        names: Requested registry keys in evaluation order.
        key: Name of the merged block.
        factory: Constructor for editable wrappers.
    """
    kind, labels, cells = part._definition_fields.merge_blocks(names)
    if len(names) == 1 and names[0] == key:
        return
    block = (
        part.elems[names[0]]
        if len(names) == 1
        else factory(kind, labels, cells, part.nodes)
    )
    for n in names:
        if n != key:
            part.delete_element(n)
    part.add_element(block, key)


def elevate_part(
    part: Serializable,
    names: list[str],
    new_names: list[str],
    update_sets: bool,
    factory: Callable,
    /,
) -> None:
    """Elevate a part with its materials and node sets.

    Args:
        part: Part defining the local mesh.
        names: Requested registry keys in evaluation order.
        new_names: Names of the elevated blocks.
        update_sets: Include new midpoint nodes in the node sets.
        factory: Constructor for editable wrappers.
    """
    keys = list(part.set_nodes) if update_sets else []
    nodes, kinds, cells, midpoints, sets = part._definition_fields.elevate_blocks(
        names, new_names, keys
    )
    new = []
    for n, kind, topology in zip(names, kinds, cells):
        old = part.elems[n]
        block = factory(kind, old._elems_index, topology)
        block.density, block.materials = old.density, old.materials
        for k, r in old.material_element_indices.items():
            block.material_element_indices[k] = r.astype(int)
        new.append(block)
    part.nodes = nodes
    for n in names:
        part.delete_element(n)
    for n, b in zip(new_names, new):
        part.add_element(b, n)
    part.mid_pt_idxmap_torch = midpoints
    _capi.part_replace_midpoints(part._definition_fields, midpoints)
    for name, rows in zip(keys, sets):
        part.set_nodes[name] = rows.numpy()


def prepare_jacobian_results(
    solver: object, assembly: object, results: list, names: list[str], native: bool, /
) -> None:
    """Restore the working conditions, factors and leaves of a multi-step objective.

    Args:
        solver: Sparse or static solver that owns this operation.
        assembly: Assembly supplying the model and working conditions.
        results: Saved equilibria in objective order.
        names: Requested registry keys in evaluation order.
        native: Use the native assembly view for this result.
    """
    for result in results:
        assembly.set_work_conditions(result.work_conditions)
        if not result.if_factorized:
            result.factorize_stiffness_matrix(assembly)
        blocks = result.jacobian
        if not blocks.keys() >= set(names):
            blocks = solver.get_jacobian(result, names)
        result.jacobian = {
            k: v.detach().clone().requires_grad_(True) for k, v in blocks.items()
        }
        result.GC = result.GC.detach().clone().requires_grad_(True)
        if native:
            result.displacement = assembly.displacement(result.GC)


def jacobian_step_fields(
    assembly: object, result: object, names: list[str], native: bool, /
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect load views and residual graphs for one adjoint step.

    Args:
        assembly: Assembly supplying the model and working conditions.
        result: Saved equilibrium and its factorization.
        names: Requested registry keys in evaluation order.
        native: Use the native assembly view for this result.

    Returns:
        Coordinates, Jacobian blocks, load leaf and both residual graphs.
    """
    assembly.set_work_conditions(result.work_conditions)
    columns = [result.jacobian[n] for n in names]
    bindings = [assembly.get_load(n) if native else assembly._loads[n] for n in names]
    loads, views = _capi.adjoint_load_views(
        [b._parameters for b in bindings], result.GC
    )
    equilibrium = assembly.assemble_force(GC=result.GC)
    for load, view in zip(bindings, views):
        load._parameters = view
    return result.GC, columns, loads, equilibrium, assembly.assemble_force(GC=result.GC)


def _fallback(solver: Any, error: Exception) -> None:
    """Release failed factors and select the configured fallback backend.

    Args:
        solver: Sparse or static solver that owns this operation.
        error: Failure from the preferred sparse backend.
    """
    from .solver.sparse_solver import logger

    if solver._release is not None:
        try:
            solver._release()
        except Exception as cleanup:  # noqa: BLE001 - preserve the original factorization failure.
            logger.warning("PARDISO cleanup failed: %s", cleanup)
    solver._pardiso = None
    if solver._backend == "pardiso":
        raise error
    logger.warning("PARDISO failed, retrying this matrix with SciPy SuperLU: %s", error)
    solver._backend = "scipy"


def factorize_sparse(solver: object, /) -> None:
    """Factorize through the configured direct backend.

    Args:
        solver: Sparse or static solver that owns this operation.
    """
    from scipy.sparse.linalg import splu

    from .solver.sparse_solver import _pardiso_solver_class, finalize

    if solver._pardiso is not None or solver._superlu is not None:
        return
    if solver._backend != "scipy":
        factory = _pardiso_solver_class() if solver.matrix.dtype == np.float64 else None
        if factory:
            try:
                solver._pardiso = factory()
                solver._release = finalize(
                    solver, solver._pardiso.free_memory, everything=True
                )
                solver._pardiso.factorize(solver.matrix)
                return
            except Exception as error:  # noqa: BLE001 - backend failures use the configured fallback.
                _fallback(solver, error)
        elif solver._backend == "pardiso":
            raise RuntimeError(
                "PARDISO requires a working runtime and a float64 matrix"
            )
    solver._superlu = splu(solver.matrix.tocsc())


def solve_sparse_array(solver: object, rhs: np.ndarray, /) -> np.ndarray:
    """Solve using cached direct factors.

    Args:
        solver: Sparse or static solver that owns this operation.
        rhs: Right-hand side vector or matrix.

    Returns:
        Solution in the same right-hand-side column order.
    """
    factorize_sparse(solver)
    if solver._pardiso:
        try:
            result = solver._pardiso.solve(solver.matrix, rhs)
            if not np.isfinite(result).all():
                raise ArithmeticError("non-finite solution")
            return result
        except Exception as error:  # noqa: BLE001 - backend failures use the configured fallback.
            _fallback(solver, error)
            factorize_sparse(solver)
    return solver._superlu.solve(rhs)
