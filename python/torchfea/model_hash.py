"""Bind Python model definitions and array buffers to the native identity calculation."""

from __future__ import annotations

import ctypes as ct
import json
from typing import Any

import numpy as np

from . import _records
from ._native import Bytes, check, lib
from .interfaces import Serializable


def _hashes(value: Any, classes: dict[str, Any] | None = None) -> tuple[str, str]:
    """Pass a definition, its class metadata and borrowed arrays to the native hash function.

    Args:
        value: Serialized value tree.
        classes: Model class metadata, or None for a standalone value.

    Returns:
        Strict and result-compatibility fingerprints.
    """
    arrays: list[np.ndarray] = []
    root = _records.write_document(value, arrays, False)
    document: bytes = (
        '{"root":' + root + ',"classes":' + json.dumps(classes or {}) + "}"
    ).encode()
    buffers: ct.Array[Bytes] = Bytes.borrow_arrays(arrays)
    hashes: ct.Array[ct.c_uint32] = (ct.c_uint32 * 2)()
    check(
        lib.torchfea_definition_hash(
            document, len(document), buffers, len(buffers), classes is not None, hashes
        )
    )
    return f"{hashes[0]:08x}", f"{hashes[1]:08x}"


def stable_hash(value: Any) -> str:
    """Hash a serialized value using the native CRC32 implementation.

    Args:
        value: Value to fingerprint.

    Returns:
        Eight lowercase hexadecimal digits.
    """
    return _hashes(value)[0]


def controller_hashes(controller: Serializable) -> tuple[str, str]:
    """Compute both identities from the same model snapshot.

    Args:
        controller: Model to serialize.

    Returns:
        Strict and result-compatibility fingerprints.
    """
    definition = controller._serialize()
    overrides = {
        name: [selected, excluded]
        for name, cls in Serializable._subclasses.items()
        for selected, excluded in [_records.class_options(cls)]
        if selected or excluded
    }
    return _hashes(definition, overrides)
