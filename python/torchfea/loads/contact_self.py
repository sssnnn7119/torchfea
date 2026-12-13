from __future__ import annotations

from dataclasses import dataclass

from .contact_base import (
    ContactBase,
    ContactBaseDefinition,
    ContactBaseParameters,
    ContactBaseRuntime,
)


@dataclass
class ContactSelfParameters(ContactBaseParameters):
    pass


@dataclass
class ContactSelfDefinition(ContactBaseDefinition):
    instance_name: str
    surface_name: str
    ignore_min_normal: float = 0.5
    ignore_max_normal: float = 1.5
    initial_detect_ratio: float = 1.5
    mesh_size: float = 1.0
    pair_batch_size: int = 256


class ContactSelfRuntime(ContactBaseRuntime):
    pass


class ContactSelf(ContactBase):
    Definition = ContactSelfDefinition
    Parameters = ContactSelfParameters
    Runtime = ContactSelfRuntime
