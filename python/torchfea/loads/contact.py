from __future__ import annotations

from dataclasses import dataclass

from .contact_base import ContactBase, ContactBaseDefinition, ContactBaseParameters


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


class Contact(ContactBase):
    __slots__ = ()
    Definition = ContactDefinition
    Parameters = ContactParameters
