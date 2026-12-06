"""Wrap editable parts imported by the native INP converter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .._native import cpu_tensors, lib
from ..controller import FEAController
from ..inp import FEA_INP, _document_result
from ..model import Assembly, Instance, Part, elements, materials
from ..solver import StaticImplicitSolver

if TYPE_CHECKING:
    from ..model.elements.base import BaseElement


@cpu_tensors()
def _editable_parts(source: bytes) -> dict[str, Part]:
    """Wrap native part tables, keeping local indices and original element labels.

    Args:
        source: INP source bytes.

    Returns:
        Named editable parts owned by the caller.
    """
    tables: list[list[Any]] = _document_result(lib.torchfea_inp_editable_parts, source)
    parts: dict[str, Part] = {}
    for name, nodes, node_sets, element_sets, surfaces, blocks in tables:
        part: Part = Part(torch.tensor(nodes, dtype=torch.get_default_dtype()))
        for key, rows in node_sets.items():
            part.set_nodes[key] = np.asarray(rows, dtype=np.int64)
        for key, labels in element_sets.items():
            part.set_elements[key] = np.asarray(labels, dtype=np.int64)
        for cell_type, labels, connectivity, width, density, regions in blocks:
            block: BaseElement = elements.initialize_element(
                cell_type,
                torch.tensor(labels, dtype=torch.int64),
                torch.tensor(connectivity, dtype=torch.int64).reshape(-1, width),
            )
            for region, law, rows, first, second in regions:
                block.set_materials(
                    getattr(materials, law)(first, second),
                    name=region,
                    element_indices=np.asarray(rows, dtype=np.int64),
                )
            block.density = np.asarray(density, dtype=float)
            part.add_element(block, name=cell_type)
        for key, faces in surfaces.items():
            part.add_surface_set(
                key,
                [(np.asarray(labels, dtype=np.int64), side) for labels, side in faces],
            )
        parts[name] = part
    return parts


@cpu_tensors()
def inp_to_controller(inp: FEA_INP, create_instance: bool = True) -> FEAController:
    """Build an editable controller using the native solver's solid-part importer.

    Args:
        inp: Parsed or edited Abaqus input document.
        create_instance: Place one instance of each imported part.

    Returns:
        Controller with an editable assembly and a static solver.
    """
    controller: FEAController = FEAController()
    controller.assembly = Assembly()
    for name, part in _editable_parts(
        inp.to_text().encode("utf-8", "surrogateescape")
    ).items():
        controller.assembly.add_part(part, name)
        if create_instance:
            controller.assembly.add_instance(Instance(name), name)
    controller.solver = StaticImplicitSolver()
    return controller
