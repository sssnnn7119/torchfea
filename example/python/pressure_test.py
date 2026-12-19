"""Differentiate the RP1 rotation increment with respect to mesh coordinates and rubber moduli."""

import csv
import logging
import sys
from pathlib import Path
from typing import cast

import torch
import torchfea as fe
from output import write_displacements

PRELOAD_STEP = "route_1_0.04kPa"
OUTPUT_STEP = "route_1_0.06kPa"


def reference_rotation(assembly: fe.Assembly, rgc: torch.Tensor) -> torch.Tensor:
    """Return the Y component of the reference point rotation vector."""
    begin, _ = assembly.get_rgc_slice("RP1")
    return rgc[begin + 4]


def rubber_parameters(part: fe.PartDefinition) -> fe.materials.NeoHookeanParameters:
    """Read the Neo-Hookean parameters of the imported C3D4 block."""
    material = part.get_element("C3D4").get_material("material_0")
    return cast(fe.materials.NeoHookeanDefinition, material).parameters


def apply_design(definition: fe.AssemblyDefinition, design: torch.Tensor) -> None:
    """Bind the nodal coordinates and both moduli to the same design tensor."""
    part = definition.get_part("final_model")
    part.parameters.nodes = design[:-2].reshape(-1, 3)
    rubber = rubber_parameters(part)
    rubber.mu = design[-2]
    rubber.kappa = design[-1]


def objective(states: dict[str, fe.StaticSensitivityState]) -> torch.Tensor:
    """Return the signed rotation increment J = Ry(0.06 kPa) - Ry(0.04 kPa)."""
    preload = states[PRELOAD_STEP]
    assembly = preload.apply()
    initial = reference_rotation(assembly, assembly.gc_to_rgc(preload.gc))

    target = states[OUTPUT_STEP]
    assembly = target.apply()
    final = reference_rotation(assembly, assembly.gc_to_rgc(target.gc))
    return final - initial


def write_sensitivity(
    output: Path, nodes: torch.Tensor, moduli: torch.Tensor, gradient: torch.Tensor
) -> None:
    """Export the nodal and material derivatives of the same objective."""
    nodal_gradient = gradient[:-2].reshape_as(nodes)
    with (output / "pressure_sensitivity.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["part", "node_index", "x", "y", "z", "dJ_dx", "dJ_dy", "dJ_dz"]
        )
        rows = torch.cat((nodes, nodal_gradient), dim=1)
        for i, row in enumerate(rows.tolist()):
            writer.writerow(["final_model", i, *(format(x, ".17g") for x in row)])

    with (output / "pressure_material_sensitivity.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["part", "element", "material", "mu", "kappa", "dJ_dmu", "dJ_dkappa"]
        )
        writer.writerow(
            [
                "final_model",
                "C3D4",
                "material_0",
                *moduli.tolist(),
                *gradient[-2:].tolist(),
            ]
        )


def main(
    path: str = "example/models/pressure_c3d4.inp",
    output_dir: str = "build/example/output/pressure_test",
    device: str = "cuda",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.DEBUG, output / "pressure_test.log", logging.DEBUG)

    part = fe.FeaInp.from_inp(path).to_part("final_model")
    definition = fe.AssemblyDefinition()
    definition.add_part(part, "final_model")
    definition.add_instance(fe.InstanceDefinition("final_model"), "final_model-1")
    definition.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 80])), "RP1"
    )
    definition.add_constraint(
        fe.constraints.CoupleDefinition("final_model-1", "surface_0_Head", "RP1"),
        "head",
    )
    definition.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("final_model-1", "surface_0_Bottom"),
        "fixed",
    )
    definition.add_load(
        fe.loads.PressureDefinition("final_model-1", "surface_1_All"), "pressure"
    )

    options = fe.solver.StaticOptions(tolerance=1e-8, worker_devices=[device])
    controller = fe.FEAController(definition, options)
    route_count = 1
    for route in range(1, route_count + 1):
        root = f"route_{route}_0.04kPa"
        target = f"route_{route}_0.06kPa"
        controller.solver.add_step(
            fe.WorkCondition(root, {"pressure": fe.loads.PressureParameters(0.04)})
        )
        controller.solver.add_step(
            fe.WorkCondition(target, {"pressure": fe.loads.PressureParameters(0.06)}),
            parent=root,
        )
    controller.save_model(output / "pressure.tfea")

    controller.solve()
    steps = [PRELOAD_STEP, OUTPUT_STEP]
    results = [controller.solver.get_result(step) for step in steps]
    for result in results:
        if not result.converged:
            print(f"{result.name} did not converge.")
            return

    preload, target = results
    preload.save(output / "pressure_preload.tres")
    target.save(output / "pressure.tres")

    model = controller.assembly
    initial = reference_rotation(model, model.gc_to_rgc(preload.gc)).item()
    rgc = model.gc_to_rgc(target.gc)
    final = reference_rotation(model, rgc).item()
    print(f"RP1 Ry at 0.04 kPa: {initial:.12g} rad")
    print(f"RP1 Ry at 0.06 kPa: {final:.12g} rad")
    print(f"Rotation increment J: {final - initial:.12g} rad")

    if fe.sensitivity.is_available():
        # The last two entries of the design vector are the shear and bulk moduli.
        nodes = part.parameters.nodes
        rubber = rubber_parameters(part)
        moduli = torch.stack((rubber.mu, rubber.kappa))
        design = torch.cat((nodes.flatten(), moduli))
        analyzer = fe.StaticSensitivityAnalyzer(definition, results)
        gradient = analyzer.get_sensitivity(steps, design, apply_design, objective)
        write_sensitivity(output, nodes, moduli, gradient)
        print(
            f"dJ/dmu = {gradient[-2].item():.12g}, dJ/dkappa = {gradient[-1].item():.12g}"
        )

    write_displacements(
        output / "pressure_displacements.csv", model, rgc, ["final_model-1"]
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
