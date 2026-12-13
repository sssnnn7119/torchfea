from __future__ import annotations

from dataclasses import dataclass

from .contact_base import (
    ContactBase,
    ContactBaseDefinition,
    ContactBaseParameters,
    ContactBaseRuntime,
)


@dataclass
class ContactParameters(ContactBaseParameters):
    pass


@dataclass
class ContactDefinition(ContactBaseDefinition):
    instance_name1: str
    instance_name2: str
    surface_name1: str
    surface_name2: str
    mesh_size: float = 1.0
    pair_batch_size: int = 256


class ContactRuntime(ContactBaseRuntime):
    pass


class Contact(ContactBase):
    Definition = ContactDefinition
    Parameters = ContactParameters
    Runtime = ContactRuntime
