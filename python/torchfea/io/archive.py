"""Binding for portable model definitions and result fields in native NPZ archives."""

from __future__ import annotations

import ctypes as ct
import os
from os import PathLike
from typing import Any

import numpy as np

from .. import _records
from .._native import Bytes, check, lib


def write_record(
    path: str | PathLike[str],
    value: dict[str, Any],
    *,
    model: ct.c_void_p | None = None,
    result: ct.c_void_p | None = None,
    include_source: bool = False,
) -> None:
    """Write an editable model definition or solver result through the native NPZ writer.

    Args:
        path: Destination archive.
        value: Result fields or a serialized editable definition.
        model: Optional native model handle to save in the same archive.
        result: Optional native equilibrium result handle.
        include_source: Include the source snapshot when writing a model.
    """
    arrays: list[np.ndarray] = []
    document: bytes = _records.write_document(value, arrays, True).encode()
    check(
        lib.torchfea_archive_write_record(
            os.fsencode(path),
            document,
            len(document),
            Bytes.borrow_arrays(arrays),
            len(arrays),
            model,
            result,
            include_source,
        )
    )


def read_record(path: str | PathLike[str], kind: str) -> dict[str, Any] | None:
    """Read a portable structured record through the C ABI.

    Args:
        path: Source NPZ archive.
        kind: Expected model or result kind.

    Returns:
        Reconstructed fields, or None for an archive without a structured record.
    """
    handle: ct.c_void_p = ct.c_void_p()
    check(lib.torchfea_archive_read_record(os.fsencode(path), ct.byref(handle)))
    if not handle.value:
        return None

    def buffer(index: int) -> ct.Array[ct.c_ubyte]:
        """Borrow a record field by native index while the handle is open.

        Args:
            index: Zero for the descriptor, one-based index for numerical data.

        Returns:
            Byte view owned by the open record.
        """
        view = Bytes()
        check(lib.torchfea_archive_record_view(handle, index, ct.byref(view)))
        return (ct.c_ubyte * view.count).from_address(view.data or 0)

    try:
        fields: dict[str, Any] = _records.read_document(
            bytes(buffer(0)).decode(), lambda index: buffer(index + 1)
        )
        if fields["kind"] != kind:
            raise ValueError(f"Expected {kind} archive, found {fields['kind']}")
        return fields
    finally:
        lib.torchfea_archive_free_record(handle)


def read_source(path: str | PathLike[str]) -> bytes | None:
    """Read the source snapshot embedded by the native writer.

    Args:
        path: Model archive.

    Returns:
        Embedded source bytes when the native snapshot is present.
    """
    data: ct.c_void_p = ct.c_void_p()
    length: ct.c_size_t = ct.c_size_t()
    check(
        lib.torchfea_archive_source(os.fsencode(path), ct.byref(data), ct.byref(length))
    )
    if not data.value:
        return None
    try:
        return ct.string_at(data, length.value)
    finally:
        lib.torchfea_library_free_bytes(data)
