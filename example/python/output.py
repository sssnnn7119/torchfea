"""Export one equilibrium field using the physical instance and reference-point slices."""

import csv
from pathlib import Path

import torch

import torchfea as fe


def write_displacements(
    path: Path, model: fe.Assembly, rgc: torch.Tensor, instances: list[str]
) -> None:
    """Write placed coordinates and displacements for each named instance."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["instance", "node_index", "x", "y", "z", "ux", "uy", "uz"])
        for instance in instances:
            nodes = model.get_instance(instance).nodes
            begin, end = model.get_rgc_slice(instance)
            displacement = rgc[begin:end].reshape(-1, 3)
            print(f"{instance} max Ux = {displacement[:, 0].max().item():.12g}")
            for i, row in enumerate(torch.cat((nodes, displacement), dim=1).tolist()):
                writer.writerow([instance, i, *row])


def save_result(
    output: Path,
    name: str,
    controller: fe.FEAController,
    instances: list[str],
    reference_point: str | None = None,
) -> list[float]:
    result = controller.solver.get_result(name)
    result.save(output / f"{name}.tres")
    gc = result.gc
    if not result.converged or gc is None:
        raise RuntimeError(f"{name} stopped at load factor {result.factor}")

    model = controller.assembly
    rgc = model.gc_to_rgc(gc)
    write_displacements(output / f"{name}_displacements.csv", model, rgc, instances)

    if reference_point is None:
        return []
    begin, end = model.get_rgc_slice(reference_point)
    values = rgc[begin:end].tolist()
    print(f"{reference_point} [ux, uy, uz, rx, ry, rz] = {values}")
    return values
