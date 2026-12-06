"""Reads the NumPy object records used by the original Python archive format."""

from __future__ import annotations

import pickle
import zipfile
from collections.abc import Callable
from functools import partial
from os import PathLike
from typing import Any

import numpy as np


class _ArrayReader(pickle.Unpickler):
    """Read legacy NumPy archive entries with a restricted class lookup."""

    def find_class(self, module: str, name: str) -> Any:
        """
        Resolves the NumPy constructors used by the serialized value tree.

        Args:
            module: Module name recorded in the serialized input.
            name: Name used for registration or lookup.

        Returns:
            Find class.
        """
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            from numpy._core import multiarray

            return getattr(multiarray, name)
        raise ValueError(f"Unsupported value type in TorchFEA archive: {module}.{name}")


def read_object(path: str | PathLike[str], name: str) -> Any:
    """
    Reads a scalar object array containing dictionaries, sequences and ndarray values.

    Args:
        path: Filesystem path to the input or output file.
        name: Name used for registration or lookup.

    Returns:
        Scalar object array containing dictionaries, sequences and ndarray values.
    """
    with zipfile.ZipFile(path) as archive, archive.open(name + ".npy") as stream:
        version: tuple[int, int] = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape: tuple[int, ...]
            dtype: Any
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported object array format {version}")
        if shape != () or dtype != np.dtype(object):
            raise ValueError(f"Expected a scalar object record for {name}")
        value: Any = _ArrayReader(stream).load()
        if (
            type(value) is not np.ndarray
            or value.shape != ()
            or value.dtype != np.dtype(object)
        ):
            raise ValueError(f"Invalid object record for {name}")
        return value.item()


def model_definition(path: str | PathLike[str]) -> Any:
    """Read the optional editable definition from a pre-record model archive.

    Args:
        path: Source model archive.

    Returns:
        Serialized model definition, or None for a solver-only archive.
    """
    with zipfile.ZipFile(path) as archive:
        if "definition.npy" not in archive.namelist():
            return None
    return read_object(path, "definition")


def result_fields(path: str | PathLike[str], *, dynamic: bool) -> dict[str, Any]:
    """Read state fields saved before structured result archives.

    Args:
        path: Source result archive.
        dynamic: Select dynamic state histories or static equilibrium fields.

    Returns:
        Result fields keyed by the current binding names.
    """
    with np.load(path, allow_pickle=False) as archive:
        return _legacy_result(archive, partial(read_object, path), dynamic)


def source_text(path: str | PathLike[str]) -> bytes:
    """Recover the source snapshot stored by the original Python archive writer.

    Args:
        path: Source model archive.

    Returns:
        UTF-8 text of the archived source files.
    """
    with np.load(path, allow_pickle=False) as archive:
        if "source_code" not in archive.files:
            raise ValueError("The .npz file does not contain 'source_code' key.")
        try:
            return archive["source_code"].tobytes()
        except ValueError:
            records: dict[str, str] = read_object(path, "source_code")
            return "".join(
                f"#========= Source code for {name} =========#\n{code}\n\n"
                for name, code in records.items()
            ).encode()


def _legacy_result(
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
