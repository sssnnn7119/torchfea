"""Reads the NumPy object records used by the original Python archive format."""

from __future__ import annotations

import pickle
import zipfile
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
