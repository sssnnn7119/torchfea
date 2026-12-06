"""Compatibility imports for the former INP converters."""

from ..io.inp import FEA_INP
from ..io.inp import from_inp as inp_to_controller

controller_to_inp = FEA_INP.from_controller

__all__ = ["controller_to_inp", "inp_to_controller"]
