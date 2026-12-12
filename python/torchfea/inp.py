"""Abaqus INP input and output."""

from __future__ import annotations

import os

from ._ffi import Handle, call
from .controller import FEAController
from .part import PartDefinition


class FeaInp:
    def __init__(self, handle: Handle):
        self._handle = handle

    @classmethod
    def from_inp(cls, path: str | os.PathLike[str]) -> FeaInp:
        return cls(call("FeaInp_from_inp", path))

    def to_part(self, name: str) -> PartDefinition:
        """Import one editable part by exact name, excluding assembly conditions."""
        return PartDefinition._read(call("FeaInp_to_part", self._handle, name))

    def to_controller(self, create_instance: bool = True) -> FEAController:
        """Import definitions. Register solver steps separately."""
        return FEAController._read(
            call("FeaInp_to_controller", self._handle, create_instance)
        )

    @classmethod
    def from_controller(
        cls,
        controller: FEAController,
        *,
        nlgeom: bool = True,
        initial_increment: float = 0.1,
        minimum_increment: float = 1e-6,
        maximum_increment: float = 0.1,
        maximum_increments: int = 1000,
        native_interactions: bool = False,
    ) -> FeaInp:
        return cls(
            call(
                "FeaInp_from_controller_with_options",
                controller._native(),
                nlgeom,
                initial_increment,
                minimum_increment,
                maximum_increment,
                maximum_increments,
                native_interactions,
            )
        )

    def to_inp(self, path: str | os.PathLike[str]) -> None:
        call("FeaInp_to_inp", self._handle, path)


def from_inp(
    inp: FeaInp | str | os.PathLike[str], create_instance: bool = True
) -> FEAController:
    deck = inp if isinstance(inp, FeaInp) else FeaInp.from_inp(inp)
    return deck.to_controller(create_instance)
