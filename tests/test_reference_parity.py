"""Check the static kernel against frozen results and the original native algorithms."""
from __future__ import annotations

import json
from pathlib import Path
import zlib

import numpy as np
import pytest
from scipy.spatial import cKDTree
import torch
import torchfea
from torchfea.model_hash import stable_hash


def _reference_checksum(value: object, checksum: int = 0) -> int:
    """Compute the tagged CRC32 byte stream used by the original Python implementation."""
    if isinstance(value, torch.Tensor):
        return _reference_checksum(value.detach().cpu().numpy(), zlib.crc32(b"tensor:", checksum))
    if isinstance(value, np.ndarray):
        checksum = zlib.crc32(b"ndarray:", checksum)
        checksum = zlib.crc32(str(value.dtype).encode(), checksum)
        checksum = zlib.crc32(json.dumps(value.shape).encode(), checksum)
        return (_reference_checksum(value.tolist(), checksum) if value.dtype == object else
                zlib.crc32(np.ascontiguousarray(value).tobytes(), checksum))
    if isinstance(value, dict):
        checksum = zlib.crc32(b"dict{", checksum)
        for key in sorted(value, key=repr):
            checksum = _reference_checksum(key, checksum)
            checksum = _reference_checksum(value[key], checksum)
        return zlib.crc32(b"}", checksum)
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[1], str) and value[1] in {"list", "tuple"}:
            checksum = _reference_checksum(value[0], zlib.crc32(b"sequence-tagged[", checksum))
        else:
            checksum = zlib.crc32(b"sequence[", checksum)
            for child in value:
                checksum = _reference_checksum(child, checksum)
        return zlib.crc32(b"]", checksum)
    return zlib.crc32((json.dumps(value, ensure_ascii=False) + ";").encode(), checksum)


@pytest.mark.parametrize("value", [
    None, True, 7, -3, -0., 1e-5, 1e-4, 1e15, 1e16, "中文",
    [1, 2, "x"], ((1, 2), "list"),
    {3: "x", "a": np.arange(6, dtype=np.int32).reshape(2, 3)},
    np.array([1., 2.], dtype=np.float32), torch.tensor([.1, .2]),
    np.array([None, "x"], dtype=object), float("nan"),
])
def test_hash_matches_original_byte_stream(value: object) -> None:
    """Retain byte-for-byte identity for arrays, tagged containers, scalars and tensors."""
    assert stable_hash(value) == f"{_reference_checksum(value):08x}"


@pytest.mark.parametrize("size", [0, 1, 16, 17, 37])
@pytest.mark.parametrize("self_contact", [False, True])
def test_contact_candidate_order_matches_reference(size: int, self_contact: bool) -> None:
    """Compare both the candidate set and its traversal order across leaf and split boundaries."""
    rng = np.random.default_rng(320 + size)
    first = rng.standard_normal((size, 3))
    second = rng.standard_normal((size + 3, 3))
    radius = .9
    tree = cKDTree(first)
    if self_contact:
        expected = tree.query_pairs(radius, output_type="ndarray").T
    else:
        cross = tree.sparse_distance_matrix(cKDTree(second), radius, output_type="coo_matrix")
        expected = np.stack((cross.row, cross.col))
    actual = torch.ops.torchfea.query_contact_pairs(torch.from_numpy(first), torch.from_numpy(second), radius, self_contact)
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize(("pressure", "coordinate"), [
    (.06, -.011745492435881024),
    (.060001, -.011745687883712328),
    (.059999, -.011745296974884693),
])
def test_equilibrium_matches_original_python(pressure: float, coordinate: float) -> None:
    """Match develop@2434996 including the original Armijo and residual convergence rules."""
    model = torchfea.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", pressure, "load")
    model.solver.tol_error = 1e-12
    result = model.solve()
    assert result.converged
    torch.testing.assert_close(result.GC, torch.tensor([0., 0., coordinate]), atol=1e-15, rtol=1e-12)
    assert len(result.time_items["assemble"]) == 3
