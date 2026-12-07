"""Integration tests for portable native archive records."""

import ctypes as ct
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
import torchfea
from torchfea import _native, _records
from torchfea.interfaces import Serializable
from torchfea.io.archive import read_record, write_record
from torchfea.solver import DynamicResult


def test_dynamic_history_and_legacy_reader(tmp_path: Path) -> None:
    """Compare new and legacy histories, including dtype, shape and an empty load.

    Args:
        tmp_path: Destination directory for both archive formats.
    """
    states: list[torch.Tensor] = [
        torch.tensor([0.0, 1.0], dtype=torch.float32),
        torch.tensor([2.0, 3.0], dtype=torch.float32),
    ]
    conditions: dict[str, torch.Tensor] = {
        "force": torch.tensor(2.0, dtype=torch.float64),
        "empty": torch.empty(0),
    }
    result: DynamicResult = DynamicResult(
        states, states, states, [0.0, 0.125], conditions, 0.25, {"step": [0.125]}, "abc"
    )
    new: Path = tmp_path / "new.npz"
    old: Path = tmp_path / "old.npz"
    result.save(str(new))
    with np.load(new, allow_pickle=False) as fields:
        assert "torchfea/record" in fields.files
        assert all(fields[key].dtype == np.uint8 for key in fields.files)
    np.savez_compressed(
        old,
        GC_list=torch.stack(states).numpy(),
        GV_list=torch.stack(states).numpy(),
        GA_list=torch.stack(states).numpy(),
        time_list=result.time_list,
        load_params={k: v.numpy() for k, v in conditions.items()},
        total_time=result.total_time,
        time_items=result.time_items,
        model_hash=result.model_hash,
    )
    for path in (new, old):
        restored: DynamicResult = DynamicResult.load(str(path))
        assert restored.time_items == result.time_items
        assert restored.time_list == result.time_list
        assert restored.model_hash == result.model_hash
        assert restored.total_time == result.total_time
        for key in ("GC_list", "GV_list", "GA_list"):
            torch.testing.assert_close(getattr(restored, key), getattr(result, key))
        torch.testing.assert_close(restored.load_params, conditions)


def test_archive_buffer_lifetime_and_failed_write(tmp_path: Path) -> None:
    """Check borrowed storage release, non-contiguous input and preservation after a failed save.

    Args:
        tmp_path: Destination directory for the structured record.
    """
    path: Path = tmp_path / "record.npz"
    values: np.ndarray = np.arange(24, dtype=">f8").reshape(4, 6)[:, ::2]
    key: tuple[str, np.int32] = ("nodes", np.int32(2))
    write_record(
        path,
        {
            "kind": "test",
            "values": {key: values},
            "scalar": np.array(3.5),
            "empty": np.empty((2, 0)),
        },
    )
    before: bytes = path.read_bytes()
    with pytest.raises(TypeError):
        write_record(path, {"kind": "test", "bad": object()})
    assert path.read_bytes() == before
    restored: dict[str, Any] | None = read_record(path, "test")
    assert restored is not None
    np.testing.assert_array_equal(restored["values"][key], values)
    restored["values"][key][0, 0] = -100
    assert values[0, 0] == 0
    assert restored["scalar"].shape == ()
    assert restored["empty"].shape == (2, 0)


def test_native_source_snapshot(tmp_path: Path) -> None:
    """Verify optional source and numerical fields share the model archive with its definition.

    Args:
        tmp_path: Destination directory for the archive and extracted text.
    """
    model: torchfea.FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    path: Path = tmp_path / "model.npz"
    source: Path = tmp_path / "source.txt"
    model.save_model(path)
    torchfea.retrieve_source_code(str(path), str(source))
    with np.load(path, allow_pickle=False) as archive:
        assert source.read_bytes() == archive["source_code"].tobytes()
        assert "nodes" in archive.files
        assert "torchfea/record" in archive.files
    model.save_model(path, if_save_source_code=False)
    with pytest.raises(ValueError, match="source_code"):
        torchfea.retrieve_source_code(str(path), str(source))


def test_native_model_archive_restores_without_original_input(tmp_path: Path) -> None:
    """Compare native solutions with and without the optional INP provenance.

    Args:
        tmp_path: Destination directory for the native archives.
    """
    fixture = Path(__file__).with_name("pressure_tetra.inp")
    lib = _native.lib
    model = _native.ModelHandle(lib.torchfea_model_read_inp, os.fsencode(fixture))
    _native.check(lib.torchfea_assembly_fix_nodes(model.ptr, b"Tet", b"Fixed"))
    _native.check(
        lib.torchfea_assembly_add_pressure(model.ptr, b"Tet", b"Loaded", 0.08, b"pressure")
    )
    with_input = tmp_path / "with_input.npz"
    without_input = tmp_path / "without_input.npz"
    _native.check(
        lib.torchfea_model_save_with_options(model.ptr, os.fsencode(with_input), False)
    )
    with np.load(with_input, allow_pickle=False) as archive:
        assert archive["input"].tobytes() == fixture.read_bytes()
        assert "mesh_layout" in archive.files
        np.savez_compressed(
            without_input,
            **{name: archive[name] for name in archive.files if name != "input"},
        )

    restored = _native.ModelHandle(lib.torchfea_model_load, os.fsencode(without_input))
    solutions: list[np.ndarray] = []
    for handle in (model, restored):
        result = ct.c_void_p()
        _native.check(
            lib.torchfea_static_solver_solve(
                handle.ptr, None, 0, 1e-10, None, ct.byref(result)
            )
        )
        try:
            displacement = (ct.c_double * 12)()
            _native.check(lib.torchfea_result_displacement(result, displacement, 12))
            solutions.append(np.array(displacement))
        finally:
            lib.torchfea_result_free(result)
    assert np.linalg.norm(solutions[0]) > 0
    np.testing.assert_array_equal(solutions[0], solutions[1])
    editable = torchfea.FEAController.load_model(without_input)
    assert set(editable.assembly.get_parts()) == {"Tet"}
    assert set(editable.assembly.get_loads()) == {"pressure"}


def test_registered_record_precision_and_exclusions() -> None:
    """Preserve precision for model snapshots and retain historical tagged archive fields."""

    class ArchiveFixture(Serializable):
        """Exercise the public serialization protocol on an application-defined class."""

        _serialized_attributes_exclude: ClassVar[list[str]] = ["temporary"]

    model: ArchiveFixture = ArchiveFixture()
    floats: torch.Tensor = torch.tensor([1 + 2**-40], dtype=torch.float64)
    integers: torch.Tensor = torch.tensor([7], dtype=torch.int64)
    model.nested = {"pair": (floats, integers)}
    model.temporary = object()
    fields, tag = model._serialize()
    assert fields["temporary"] == (None, "NoneType")
    (pair, kind) = fields["nested"][0]["pair"]
    assert kind == "tuple"
    assert pair[0][0].dtype == np.float32 and pair[1][0].dtype == np.int32
    full, _ = model._definition_record()
    stored = full["nested"][0]["pair"][0][0][0]
    floats.zero_()
    assert stored.dtype == np.float64 and stored[0] == 1 + 2**-40
    restored: ArchiveFixture = ArchiveFixture._deserialize((fields, tag))
    assert isinstance(restored.nested["pair"], list)
    assert restored.temporary is None


def test_custom_value_callbacks_round_trip() -> None:
    """Honor custom field encoders and decoders when calling the inherited entry points."""

    class CustomRecordFixture(Serializable):
        """Translate a scalar field through a class-provided codec."""

        @staticmethod
        def _serialize_obj(value: int) -> tuple[str, str]:
            """Encode the integer field as its textual representation."""
            return str(value), "custom"

        @staticmethod
        def _deserialize_obj(data: tuple[str, str]) -> int:
            """Restore the scalar from the custom record."""
            assert data[1] == "custom"
            return int(data[0])

    model: CustomRecordFixture = CustomRecordFixture()
    model.value = 27
    record = model._serialize()
    assert record[0]["value"] == ("27", "custom")
    assert CustomRecordFixture._deserialize(record).value == 27


def test_invalid_native_buffer_reference() -> None:
    """Reject invalid array references before handing them to the buffer reader."""
    for fields in ([-1, "<f8", []], [0, "<f8", [-1]], [0, "O", [1]]):
        with pytest.raises(ValueError):
            _records.unpack(
                {"array": fields}, lambda _: pytest.fail("invalid buffer read")
            )


def test_assembly_registry_and_archive_fields() -> None:
    """Read registered loads through the public API and restore them from a model record."""
    assembly = torchfea.Assembly()
    load = torchfea.loads.Pressure("Tet", "Loaded", 0.08)
    assembly.add_load(load, "pressure")
    loads = assembly.get_loads()
    assert loads["pressure"] is assembly.get_load("pressure") is load
    loads.clear()
    assert assembly.get_load("pressure") is load
    fields, tag = assembly._serialize()
    assert (
        set(fields)
        == set(assembly.serialized_attributes)
        == {
            "parts",
            "instances",
            "reference_points",
            "loads",
            "constraints",
            "boundaries",
        }
    )
    restored = torchfea.Assembly._deserialize((fields, tag))
    assert list(restored.get_loads()) == ["pressure"]
    torch.testing.assert_close(
        restored.get_load("pressure").parameters, load.parameters
    )
    assembly.delete_load("pressure")
    assert assembly.get_loads() == {}


def test_plain_records_and_native_loads_have_distinct_responsibilities() -> None:
    """Round-trip a host record and check that a restored load exposes only its prescribed data."""
    conditions = torchfea.WorkCondition()
    restored = type(conditions)._deserialize(conditions._serialize())
    assert not hasattr(restored, "_definition_fields")
    assert not hasattr(restored, "_child_wrappers")
    assert restored.load_enabled == conditions.load_enabled

    for load, width in (
        (torchfea.loads.BodyForce("Tet", "C3D4"), 3),
        (torchfea.loads.Pressure("Tet", "Loaded", 0.1), 1),
        (torchfea.loads.Concentrate_Force("rp", [1, 2, 3]), 3),
        (torchfea.loads.Moment("rp", [1, 2, 3]), 3),
    ):
        design = torch.arange(width, dtype=torch.float32, requires_grad=True)
        load.parameters = design
        assert load.parameters.shape == (() if width == 1 else (3,))
        torch.testing.assert_close(
            torch.autograd.grad(load.parameters.sum(), design)[0],
            torch.ones_like(design),
        )
        copy = type(load)._deserialize(load._definition_record())
        torch.testing.assert_close(copy.parameters, load.parameters)
        assert not hasattr(copy, "_child_wrappers")
        assert not hasattr(copy, "_assembly")
        assert not hasattr(copy, "get_stiffness")
        with pytest.raises(AttributeError):
            copy._element = None
