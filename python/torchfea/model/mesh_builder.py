"""Marshals placed mesh tables and material tensors to the native assembly builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torchfea import _capi

from .._native import ModelHandle

if TYPE_CHECKING:
    from typing import Any

    from torchfea.model.elements.base import BaseElement
    from torchfea.model.part import Part


def restore_parts(model: ModelHandle, source: bytes, instance: str) -> dict[str, Part]:
    """Bind native geometry and material snapshots to ordinary editable parts.

    Args:
        model: Compiled mesh containing the current node and material values.
        source: Retained input deck containing original labels and authored sets.
        instance: Name of the unqualified part in an imported input deck.

    Returns:
        Editable parts with local node numbering.
    """
    from ..converters.inp import _editable_parts
    from . import elements
    from .part import Part

    with model.tensor_assembly() as handle:
        nodes: torch.Tensor = _capi.archived_nodes(handle)
        if source:
            parts_by_name: dict[str, Part] = _editable_parts(source)
            if instance:
                part: Part = parts_by_name[instance]
                part.nodes = nodes
                keys, rows = _capi.node_sets(handle)
                part.set_nodes = {key: row.numpy() for key, row in zip(keys, rows)}
                for key in part.elems:
                    labels, cells, *material = _capi.element_data(handle, key)
                    block = elements.initialize_element(key, labels, cells)
                    _restore_material(block, *material)
                    part.elems[key] = block
            return parts_by_name
        names: Any
        sizes: Any
        owners: Any
        keys: Any
        types: Any
        tables: Any
        names, sizes, owners, keys, types, tables = _capi.placed_tables(handle)
        parts: list[Part] = [Part(points.clone()) for points in nodes.split(sizes)]
        next_label: list[int] = [0] * len(names)
        for owner, key, cell_type, table in zip(owners, keys, types, tables):
            part: Any = parts[owner]
            if not cell_type:
                part.set_nodes[key] = table.flatten().numpy()
            elif cell_type in ("T3", "T6", "Q4", "Q8"):
                if key not in part.surfaces:
                    part.surfaces[key] = []
                _capi.surfaces_append_connectivity(
                    part.surfaces._definition_fields, key, table
                )
            else:
                labels: torch.Tensor = torch.arange(
                    next_label[owner], next_label[owner] + len(table)
                )
                next_label[owner] += len(table)
                block: BaseElement = elements.initialize_element(
                    cell_type, labels, table
                )
                instance: Any = names[owner]
                qualified: str = f"{len(instance.encode())}:{instance}{key}"
                density: Any
                regions: Any
                laws: Any
                rows: Any
                counts: Any
                params: Any
                _, _, density, regions, laws, rows, counts, params = _capi.element_data(
                    handle, qualified
                )
                _restore_material(block, density, regions, laws, rows, counts, params)
                part.add_element(block, key)
    return dict(zip(names, parts))


def _restore_material(
    block: BaseElement,
    density: torch.Tensor,
    names: list[str],
    laws: list[str],
    rows: list[torch.Tensor],
    counts: list[int],
    parameters: list[torch.Tensor],
) -> None:
    """Bind the native material regions to the element's registered material classes.

    Args:
        block: Destination solid element block.
        density: Optional per-element density.
        names: Registered region names.
        laws: Constitutive class of each region.
        rows: Local element indices or scalar whole-block indicators.
        counts: Parameter count for each constitutive law.
        parameters: Native parameters in region order.
    """
    from .elements import materials

    block.density = density if density.numel() else None
    offset: int = 0
    for name, law, indices, count in zip(names, laws, rows, counts):
        material = getattr(materials, law)(*parameters[offset : offset + count])
        block.set_materials(material, name, indices.numpy() if indices.ndim else None)
        offset += count
