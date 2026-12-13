"""Solve the C3D4 pressure example and differentiate the head rotation."""

import csv
import logging
import sys
from pathlib import Path

import torch

import torchfea as fe

OUTPUT_STEP = "route_1_0.06kPa"


def reference_rotation(runtime: fe.AssemblyRuntime, gc: torch.Tensor) -> torch.Tensor:
    begin, _ = runtime.get_rgc_slice("RP1")
    return runtime.gc_to_rgc(gc)[begin + 4]


def set_nodes(assembly: fe.Assembly, nodes: torch.Tensor) -> None:
    assembly.get_part("final_model").set_parameters(fe.PartParameters(nodes))


def objective(states: dict[str, fe.solver.StaticSensitivityState]) -> torch.Tensor:
    state = states[OUTPUT_STEP]
    return reference_rotation(state.runtime, state.gc)


def write_csv(
    path: Path, nodes: torch.Tensor, values: torch.Tensor, columns: list[str]
) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["part", "node_index", "x", "y", "z", *columns])
        rows = torch.cat((nodes.detach().cpu(), values.detach().cpu()), dim=1)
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
    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "final_model")
    assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model-1")
    assembly.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 80])), "RP1"
    )
    assembly.add_constraint(
        fe.constraints.CoupleDefinition("final_model-1", "surface_0_Head", "RP1"),
        "head",
    )
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("final_model-1", "surface_0_Bottom"),
        "fixed",
    )
    assembly.add_load(
        fe.loads.PressureDefinition("final_model-1", "surface_1_All"), "pressure"
    )

    options = fe.solver.StaticOptions(
        tolerance=1e-8, worker_devices=["cpu", "cpu", device, device]
    )
    controller = fe.FEAController(assembly, options)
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

    runtime = controller.assembly.get_runtime(result.execution_device)
    gc = gc.to(runtime.device)
    print(
        f"Head reference-point rotation about y: {reference_rotation(runtime, gc).item():.12g} rad"
    )
    nodes = runtime.get_instance("final_model-1").nodes
    begin, end = runtime.get_rgc_slice("final_model-1")
    displacements = runtime.gc_to_rgc(gc)[begin:end].reshape(-1, 3)
    write_csv(
        output / "pressure_displacements.csv", nodes, displacements, ["ux", "uy", "uz"]
    )

    design = controller.assembly.get_part("final_model").nodes
    gradient = controller.sensitivity_analyzer.get_sensitivity(
        OUTPUT_STEP, design, set_nodes, objective
    )
    write_csv(
        output / "pressure_sensitivity.csv",
        design,
        gradient,
        ["dRy_dx", "dRy_dy", "dRy_dz"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
