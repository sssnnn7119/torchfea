"""Marshals placed mesh tables and material tensors to the native assembly builder."""

import torch

from .._native import Array, InstanceMesh, MeshTable, ModelHandle, lib
from ._imported_part import apply_block_materials


def build_mesh(instances):
    """Copies local mesh tables into one native mesh and retains differentiable placements."""
    placed, tables, buffers = [], [], []

    def table(index, name, cell_type, values):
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
        nodes = instance.nodes.to(device="cpu", dtype=torch.float64).contiguous()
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


def apply_materials(model, instances):
    """Binds material parameters to each placed copy of its source block."""
    for name, instance in instances.items():
        for block_name, block in instance.elems.items():
            key = f"{len(name.encode())}:{name}{block_name}"
            apply_block_materials(model, key, block)


def restore_parts(model, nodes):
    """Restores the placed topology of an archive created directly by a C caller."""
    from . import elements
    from .part import Part

    with model.tensor_assembly() as handle:
        names, sizes, owners, keys, types, tables = torch.ops.torchfea.placed_tables(
            handle
        )
        parts = [Part(points.clone()) for points in nodes.split(sizes)]
        next_label = [0] * len(names)
        for owner, key, cell_type, table in zip(owners, keys, types, tables):
            part = parts[owner]
            if not cell_type:
                part.set_nodes[key] = table.flatten().numpy()
            elif cell_type in ("T3", "T6", "Q4", "Q8"):
                if not hasattr(part.surfaces, "_connectivity"):
                    part.surfaces._connectivity = {}
                if key not in part.surfaces:
                    part.surfaces[key] = []
                part.surfaces._connectivity.setdefault(key, []).append(table)
            else:
                labels = torch.arange(next_label[owner], next_label[owner] + len(table))
                next_label[owner] += len(table)
                block = elements.initialize_element(cell_type, labels, table)
                instance = names[owner]
                qualified = f"{len(instance.encode())}:{instance}{key}"
                _, _, density, regions, laws, rows, counts, params = (
                    torch.ops.torchfea.element_data(handle, qualified)
                )
                block.density = density if density.numel() else None
                offset = 0
                for region, law, indices, count in zip(regions, laws, rows, counts):
                    material = getattr(elements.materials, law)(
                        *params[offset : offset + count]
                    )
                    block.set_materials(
                        material, region, indices.numpy() if indices.ndim else None
                    )
                    offset += count
                part.add_element(block, key)
    return dict(zip(names, parts))
