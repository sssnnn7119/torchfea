"""Solve the C3D4 pressure example and differentiate the head rotation."""

import csv
import logging
import sys
from pathlib import Path

import torch
import torchfea as fe
from output import write_displacements

OUTPUT_STEP = "route_1_0.06kPa"


def reference_rotation(assembly: fe.Assembly, rgc: torch.Tensor) -> torch.Tensor:
    begin, _ = assembly.get_rgc_slice("RP1")
    return rgc[begin + 4]


def set_nodes(definition: fe.AssemblyDefinition, nodes: torch.Tensor) -> None:
    """Connect the original mesh to the design graph before constructing the assembly."""
    definition.get_part("final_model").parameters = fe.PartParameters(nodes)


def objective(states: dict[str, fe.StaticSensitivityState]) -> torch.Tensor:
    state = states[OUTPUT_STEP]
    assembly = state.assembly
    return reference_rotation(assembly, assembly.gc_to_rgc(state.gc))


def write_sensitivity(path: Path, nodes: torch.Tensor, gradient: torch.Tensor) -> None:
    """Write the rotation gradient at each original part node."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["part", "node_index", "x", "y", "z", "dRy_dx", "dRy_dy", "dRy_dz"]
        )
        rows = torch.cat((nodes, gradient), dim=1)
        for i, row in enumerate(rows.tolist()):
            writer.writerow(["final_model", i, *(format(x, ".17g") for x in row)])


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

    options = fe.solver.StaticOptions(
        tolerance=1e-8, worker_devices=["cpu", "cpu", device, device]
    )
    controller = fe.FEAController(definition, options)
    for route in range(1, 5):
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
    # Export the final equilibrium of the first route.
    result = controller.solver.get_result(OUTPUT_STEP)
    result.save(output / "pressure.tres")
    print(f"Converged: {result.converged}, load factor: {result.factor}")
    gc = result.gc
    if not result.converged or gc is None:
        return

    design = definition.get_part("final_model").parameters.nodes
    analyzer = fe.StaticSensitivityAnalyzer(definition, [result])
    gradient = analyzer.get_sensitivity(OUTPUT_STEP, design, set_nodes, objective)
    write_sensitivity(output / "pressure_sensitivity.csv", design, gradient)

    model = controller.assembly
    rgc = model.gc_to_rgc(gc)
    angle = reference_rotation(model, rgc).item()
    print(f"Head reference-point rotation about y: {angle:.12g} rad")
    write_displacements(
        output / "pressure_displacements.csv", model, rgc, ["final_model-1"]
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
