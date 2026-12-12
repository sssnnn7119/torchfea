import os
from typing import Never

from .controller import FEAController
from .part import PartDefinition

class FeaInp:
    def __init__(self, handle: Never) -> None: ...
    @classmethod
    def from_inp(cls, path: str | os.PathLike[str]) -> FeaInp: ...
    def to_part(self, name: str) -> PartDefinition: ...
    def to_controller(self, create_instance: bool = True) -> FEAController: ...
    @classmethod
    def from_controller(
        cls,
        controller: FEAController,
        *,
        nlgeom: bool = True,
        initial_increment: float = 0.1,
        minimum_increment: float = 1e-06,
        maximum_increment: float = 0.1,
        maximum_increments: int = 1000,
        native_interactions: bool = False,
    ) -> FeaInp: ...
    def to_inp(self, path: str | os.PathLike[str]) -> None: ...

def from_inp(
    inp: FeaInp | str | os.PathLike[str], create_instance: bool = True
) -> FEAController: ...
