from typing import ClassVar

from ..component import TensorLike
from .contact_base import ContactBase, ContactBaseDefinition, ContactBaseParameters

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

class Contact(ContactBase[ContactParameters]):
    Definition: ClassVar[type[ContactDefinition]]
    Parameters: ClassVar[type[ContactParameters]]
    @property
    def definition(self) -> ContactDefinition: ...
    def get_definition(self) -> ContactDefinition: ...
