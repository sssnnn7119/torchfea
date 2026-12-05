from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ..controller import FEAController
from ..inp import FEA_INP
from ..model import Assembly, Instance, Part, elements, materials

if TYPE_CHECKING:
    from typing import Any

    from torchfea.inp import Elements, Materials
    from torchfea.model.elements.base import BaseElement
    from torchfea.model.elements.materials.hyperelastic import NeoHookean
    from torchfea.model.elements.materials.linear import LinearElastic


def inp_to_controller(inp: FEA_INP, create_instance: bool = True) -> FEAController:
    """
    Builds editable parts from the typed input, optionally placing one instance of each.

    Args:
        inp: Parsed Abaqus input model.
        create_instance: Whether to create an instance for each imported part.

    Returns:
        Editable parts from the typed input, optionally placing one instance of
        each.
    """
    from ..solver import StaticImplicitSolver

    with torch.device("cpu"):
        controller: FEAController = _editable_controller(inp, create_instance)
    controller.solver = StaticImplicitSolver()
    return controller


def _node_rows(
    original_labels: np.ndarray,
    sorted_labels: np.ndarray,
    order: np.ndarray,
    part_name: str,
) -> np.ndarray:
    """
    Translate original Abaqus node labels to local mesh rows.

    Args:
        original_labels: Abaqus node labels to translate to local rows.
        sorted_labels: Sorted labels of the current part.
        order: Local row index for each sorted label.
        part_name: Part name for diagnostics.

    Returns:
        Node rows.
    """
    positions: np.ndarray = np.searchsorted(sorted_labels, original_labels)
    if np.any(positions >= len(sorted_labels)) or np.any(
        sorted_labels[positions] != original_labels
    ):
        raise ValueError(f"Unknown node label in part '{part_name}'.")
    return order[positions]


def _editable_controller(inp: FEA_INP, create_instance: bool) -> FEAController:
    """
    Resolves Abaqus labels and material sections to independent part definitions.

    Args:
        inp: Parsed Abaqus input model.
        create_instance: Whether to create an instance for each imported part.

    Returns:
        Editable controller.
    """
    assembly_now: Assembly = Assembly()
    if not inp.part:
        raise NotImplementedError("The solver importer needs part-based solid meshes.")
    for source in inp.part:
        nodes: np.ndarray = source.nodes
        if not len(nodes):
            raise ValueError(f"Part '{source.name}' has no numeric nodes.")
        labels: np.ndarray = nodes[:, 0].astype(np.int64)
        order: np.ndarray = np.argsort(labels)
        sorted_labels: np.ndarray = labels[order]

        part_now: Part = Part(
            torch.tensor(
                nodes[:, 1:],
                device="cpu",
                dtype=torch.get_default_dtype(),
            )
        )
        for node_set in source.node_sets:
            part_now.set_nodes[node_set.name] = _node_rows(
                source.node_set_labels(node_set.name) - 1,
                sorted_labels,
                order,
                source.name,
            )
        for element_set in source.element_sets:
            part_now.set_elements[element_set.name] = (
                source.element_set_labels(element_set.name) - 1
            )
        assembly_now.add_part(part_now, name=source.name)
        if create_instance:
            assembly_now.add_instance(Instance(source.name), name=source.name)
        # Repeated blocks of the same type are merged, retaining original labels.
        for element_type in sorted({block.element_type for block in source.elements}):
            blocks: list[Elements] = [
                block for block in source.elements if block.element_type == element_type
            ]
            element_labels: np.ndarray = np.concatenate(
                [block.labels for block in blocks]
            )
            connectivity: np.ndarray = np.concatenate(
                [block.connectivity for block in blocks]
            )
            element: BaseElement = elements.initialize_element(
                element_type=element_type,
                elems_index=torch.tensor(element_labels - 1, dtype=torch.int64),
                elems=torch.tensor(
                    _node_rows(connectivity - 1, sorted_labels, order, source.name),
                    dtype=torch.int64,
                ),
                part=part_now,
            )
            assigned: np.ndarray = np.zeros(len(element_labels), dtype=bool)
            density: np.ndarray = np.zeros(len(element_labels))
            for region, section in enumerate(source.sections):
                indices: np.ndarray = np.flatnonzero(
                    np.isin(
                        element_labels, source.element_set_labels(section.element_set)
                    )
                )
                if not len(indices):
                    continue
                if np.any(assigned[indices]):
                    raise ValueError(f"Overlapping sections in part '{source.name}'.")
                material: Materials = next(
                    mat for mat in inp.material if mat.name == section.material
                )
                if material.elastic is not None:
                    mat: LinearElastic | NeoHookean = materials.LinearElastic(
                        material.elastic.young_modulus, material.elastic.poisson_ratio
                    )
                elif (
                    material.hyperelastic is not None
                    and material.hyperelastic.model == "NEO HOOKE"
                ):
                    c10: float
                    d1: float
                    c10, d1 = material.hyperelastic.constants[:2]
                    if d1 <= 0:
                        raise NotImplementedError(
                            "Solver import needs a compressible Neo-Hookean material."
                        )
                    mat = materials.NeoHookean(2 * c10, 2 / d1)
                else:
                    raise NotImplementedError(
                        f"Unsupported solver material '{material.name}'."
                    )
                element.set_materials(
                    mat, name=f"material-{region}", element_indices=indices
                )
                if material.density is not None:
                    density[indices] = material.density.value
                assigned[indices] = True
            if not np.all(assigned):
                raise ValueError(f"Unassigned solid section in part '{source.name}'.")
            element.density = density
            part_now.add_element(element, name=element_type)
        for surface in source.surfaces:
            if surface.surface_type != "ELEMENT":
                continue
            faces: list[Any] = []
            for entry in surface.entries:
                if not entry.face.upper().startswith("S"):
                    raise NotImplementedError(
                        "Solver import requires numbered solid faces."
                    )
                ids: np.ndarray = (
                    np.array([int(entry.target)])
                    if entry.target.isdigit()
                    else source.element_set_labels(entry.target)
                )
                faces.append((ids - 1, int(entry.face[1:]) - 1))
            part_now.add_surface_set(surface.name, faces)
    controller: FEAController = FEAController()
    controller.assembly = assembly_now
    return controller
