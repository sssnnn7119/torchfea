"""Native input-deck reader."""

import os

from ._native import ModelHandle, lib


class FEA_INP:
    def __init__(self):
        """Creates an empty reader for a C3D4 input deck."""
        self._model = None

    def read_inp(self, path):
        """Reads and validates the input deck using the native importer."""
        self._model = ModelHandle(lib.torchfea_read_inp, os.fsencode(path))
