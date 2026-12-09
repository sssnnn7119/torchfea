"""Read saved FE models/results as contact-only benchmark inputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from torchfea import load_model
from torchfea.model.loads.contact import ContactBase, ContactSelf
from torchfea.solver import StaticResult

from benchmarks._contact_legacy import LegacyContact, LegacyContactSelf
from benchmarks._contact_previous import PreviousContact, PreviousContactSelf


@dataclass(slots=True)
class ArchiveCase:
    contacts: list[ContactBase | LegacyContact | LegacyContactSelf]
    rgc: list[torch.Tensor]
    surface_description: str
    elements_per_side: int


def make_archive_case(
    model_path: Path, result_path: Path, implementation: str, pair_batch_size: int,
) -> ArchiveCase:
    controller = load_model(model_path)
    result = StaticResult.load(result_path)
    assembly = controller.assembly
    if result.work_conditions is not None:
        assembly.set_work_conditions(result.work_conditions)
    rgc = assembly.refine_RGC(assembly._GC2RGC(result.GC))
    contacts: list[ContactBase | LegacyContact | LegacyContactSelf] = []
    descriptions: list[str] = []
    element_count = 0
    for load in assembly._loads_enabled:
        if not isinstance(load, ContactBase):
            continue
        if implementation == "optimized":
            contact = load
            contact.pair_batch_size = pair_batch_size
        else:
            # Instantiate explicitly: do not change class pointers or mutate the
            # saved model. Legacy and previous classes use different registries.
            if isinstance(load, ContactSelf):
                self_type = LegacyContactSelf if implementation == "legacy" else PreviousContactSelf
                contact = self_type(
                    load.instance_name, load.surface_name,
                    ignore_min_normal=load._ignore_min_normal,
                    ignore_max_normal=load._ignore_max_normal,
                    initial_detact_ratio=load._initial_detact_ratio,
                    mesh_size=load.mesh_size,
                )
            else:
                pair_type = LegacyContact if implementation == "legacy" else PreviousContact
                contact = pair_type(load.instance_name1, load.instance_name2,
                                    load.surface_name1, load.surface_name2, mesh_size=load.mesh_size)
            contact._parameters = load._parameters
            contact.set_RGC_index(load._RGC_index)
            contact.initialize(assembly)
        contacts.append(contact)
        descriptions.append(type(contact.surface_element1).__name__)
        element_count += contact.surface_element1._elems.shape[0]
    if not contacts:
        raise ValueError("The saved model has no enabled Contact/ContactSelf loads.")
    return ArchiveCase(contacts, rgc, "+".join(descriptions), element_count)
