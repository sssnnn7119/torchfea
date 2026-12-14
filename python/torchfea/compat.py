"""Import legacy TorchFEA model archives."""

from __future__ import annotations

import os
from collections.abc import Sequence

from ._ffi import call
from .component import Device
from .controller import FEAController
from .solver.static.solver import _devices


def load_legacy_model(
    path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
) -> FEAController:
    """Import an NPZ model with one root step named ``legacy`` and one CPU worker by default."""
    requested = _devices(devices)
    return FEAController._read(
        call("Compat_load_legacy_model", path, requested, len(requested))
    )
