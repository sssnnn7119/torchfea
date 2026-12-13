from typing import ClassVar

from ..component import Device, TensorLike
from .contact_base import (
    ContactBase,
    ContactBaseDefinition,
    ContactBaseParameters,
    ContactBaseRuntime,
)

class ContactSelfParameters(ContactBaseParameters):
    def __init__(
        self,
        penalty_distance_f: TensorLike,
        penalty_factor_f: TensorLike,
        penalty_start_g: TensorLike,
        penalty_end_g: TensorLike,
        penalty_threshold_h: TensorLike,
        penalty_ratio_h: TensorLike,
    ) -> None: ...

class ContactSelfDefinition(ContactBaseDefinition):
    instance_name: str
    surface_name: str
    ignore_min_normal: float
    ignore_max_normal: float
    initial_detect_ratio: float
    mesh_size: float
    pair_batch_size: int
    def __init__(
        self,
        instance_name: str,
        surface_name: str,
        ignore_min_normal: float = 0.5,
        ignore_max_normal: float = 1.5,
        initial_detect_ratio: float = 1.5,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None: ...

class ContactSelfRuntime(ContactBaseRuntime): ...

class ContactSelf(ContactBase[ContactSelfParameters]):
    Definition: ClassVar[type[ContactSelfDefinition]]
    Parameters: ClassVar[type[ContactSelfParameters]]
    Runtime: ClassVar[type[ContactSelfRuntime]]
    @property
    def definition(self) -> ContactSelfDefinition: ...
    def get_definition(self) -> ContactSelfDefinition: ...
    def get_parameters(self) -> ContactSelfParameters | None: ...
    @property
    def parameters(self) -> ContactSelfParameters | None: ...
    @parameters.setter
    def parameters(self, value: ContactSelfParameters) -> None: ...
    def set_parameters(self, parameters: ContactSelfParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> ContactSelfRuntime: ...
