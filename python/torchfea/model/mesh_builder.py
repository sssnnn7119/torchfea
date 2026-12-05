"""Marshals placed mesh tables and material tensors to the native assembly builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .._native import Array, InstanceMesh, MeshTable, ModelHandle, lib
from ._imported_part import apply_block_materials

if TYPE_CHECKING:
    from typing import Any

    from torchfea.model.elements.base import BaseElement
    from torchfea.model.part import Instance, Part


def build_mesh(instances: dict[str, Instance]) -> ModelHandle:
    """
    Copies local mesh tables into one native mesh and retains differentiable placements.

    Args:
        instances: Placed instances indexed by assembly name.

    Returns:
        Build mesh.
    """
    placed: list[Any]
    tables: list[Any]
    buffers: list[Any]
    placed, tables, buffers = [], [], []

    def table(
        index: int,
        name: str,
        cell_type: bytes | None,
        values: np.ndarray | torch.Tensor,
    ) -> None:
        """
        Build a borrowed C connectivity table for a placed instance.

        Args:
            index: Zero-based position in the requested collection.
            name: Name used for registration or lookup.
            cell_type: Abaqus element type used to select the integration kernel.
            values: Values in the order required by the receiving object.
        """
        values = torch.as_tensor(values)
        if values.numel() and (
            values.dtype
            not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
            or values.min().item() < 0
            or values.max().item() > 2147483647
        ):
            raise ValueError(f"Invalid node indices in {name!r}")
        values = values.to(device="cpu", dtype=torch.int32).contiguous()
        buffers.append(values)
        tables.append(
            MeshTable(
                index, name.encode(), cell_type, values.data_ptr(), values.numel()
            )
        )

    for index, (name, instance) in enumerate(instances.items()):
        nodes: torch.Tensor = instance.nodes.to(
            device="cpu", dtype=torch.float64
        ).contiguous()
        if nodes.ndim != 2 or nodes.shape[1] != 3:
            raise ValueError("Instance coordinates must have shape (node_count, 3)")
        buffers.append(nodes)
        placed.append(InstanceMesh(name.encode(), Array.borrow(nodes)))
        for block_name, block in instance.elems.items():
            if (
                block._elems.ndim != 2
                or block._elems.shape[1] != block.num_nodes_per_elem
            ):
                raise ValueError(f"Invalid connectivity for {block_name!r}")
            table(index, block_name, type(block).__name__.encode(), block._elems)
        for set_name, rows in instance.set_nodes.items():
            table(index, set_name, None, rows)
        for surface in instance.surfaces.keys():
            for face in instance.part.extract_surfaces(surface):
                table(index, surface, type(face).__name__.encode(), face._elems)
    return ModelHandle(
        lib.torchfea_create_assembly,
        (InstanceMesh * len(placed))(*placed),
        len(placed),
        (MeshTable * len(tables))(*tables),
        len(tables),
    )


def apply_materials(model: ModelHandle, instances: dict[str, Instance]) -> None:
    """
    Binds material parameters to each placed copy of its source block.

    Args:
        model: Handle to the native model definition.
        instances: Placed instances indexed by assembly name.
    """
    for name, instance in instances.items():
        for block_name, block in instance.elems.items():
            key: str = f"{len(name.encode())}:{name}{block_name}"
            apply_block_materials(model, key, block)


def restore_parts(model: ModelHandle, nodes: torch.Tensor) -> dict[str, Part]:
    """
    Restores the placed topology of an archive created directly by a C caller.

    Args:
        model: Handle to the native model definition.
        nodes: Nodal coordinates in connectivity order.

    Returns:
        Placed topology of an archive created directly by a C caller.
    """
    from . import elements
    from .part import Part

    with model.tensor_assembly() as handle:
        names: Any
        sizes: Any
        owners: Any
        keys: Any
        types: Any
        tables: Any
        names, sizes, owners, keys, types, tables = torch.ops.torchfea.placed_tables(
            handle
        )
        parts: list[Part] = [Part(points.clone()) for points in nodes.split(sizes)]
        next_label: list[int] = [0] * len(names)
        for owner, key, cell_type, table in zip(owners, keys, types, tables):
            part: Any = parts[owner]
            if not cell_type:
                part.set_nodes[key] = table.flatten().numpy()
            elif cell_type in ("T3", "T6", "Q4", "Q8"):
                if not hasattr(part.surfaces, "_connectivity"):
                    part.surfaces._connectivity = {}
                if key not in part.surfaces:
                    part.surfaces[key] = []
                part.surfaces._connectivity.setdefault(key, []).append(table)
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
                _, _, density, regions, laws, rows, counts, params = (
                    torch.ops.torchfea.element_data(handle, qualified)
                )
                block.density = density if density.numel() else None
                offset: int = 0
                for region, law, indices, count in zip(regions, laws, rows, counts):
                    material: Any = getattr(elements.materials, law)(
                        *params[offset : offset + count]
                    )
                    block.set_materials(
                        material, region, indices.numpy() if indices.ndim else None
                    )
                    offset += count
                part.add_element(block, key)
    return dict(zip(names, parts))
