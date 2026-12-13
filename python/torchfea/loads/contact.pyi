from typing import ClassVar

from ..component import Device, TensorLike
from .contact_base import (
    ContactBase,
    ContactBaseDefinition,
    ContactBaseParameters,
    ContactBaseRuntime,
)

class ContactParameters(ContactBaseParameters):
    def __init__(
        self,
        penalty_distance_f: TensorLike,
        penalty_factor_f: TensorLike,
        penalty_start_g: TensorLike,
        penalty_end_g: TensorLike,
        penalty_threshold_h: TensorLike,
        penalty_ratio_h: TensorLike,
    ) -> None: ...

class ContactDefinition(ContactBaseDefinition):
    instance_name1: str
    instance_name2: str
    surface_name1: str
    surface_name2: str
    mesh_size: float
    pair_batch_size: int
    def __init__(
        self,
        instance_name1: str,
        instance_name2: str,
        surface_name1: str,
        surface_name2: str,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None: ...

class ContactRuntime(ContactBaseRuntime): ...

class Contact(ContactBase[ContactParameters]):
    Definition: ClassVar[type[ContactDefinition]]
    Parameters: ClassVar[type[ContactParameters]]
    Runtime: ClassVar[type[ContactRuntime]]
    @property
    def definition(self) -> ContactDefinition: ...
    def get_definition(self) -> ContactDefinition: ...
    def get_parameters(self) -> ContactParameters | None: ...
    @property
    def parameters(self) -> ContactParameters | None: ...
    @parameters.setter
    def parameters(self, value: ContactParameters) -> None: ...
    def set_parameters(self, parameters: ContactParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> ContactRuntime: ...
