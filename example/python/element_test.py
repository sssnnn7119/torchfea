"""Compare six solid elements under the same body force."""

import csv
import logging
import sys
from pathlib import Path

import torchfea as fe
from output import save_result


def solve_element(models: Path, output: Path, device: str, element: str) -> list[float]:
    name = f"element_{element.lower()}"
    part = fe.FeaInp.from_inp(models / f"{name}.inp").to_part("Part-1")
    z = part.parameters.nodes[:, 2]
    part.add_node_set((z.abs() < 0.1).nonzero().flatten(), "bottom")
    part.add_node_set(((z - 100).abs() < 0.1).nonzero().flatten(), "top")

    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "Part-1")
    assembly.add_instance(fe.InstanceDefinition("Part-1"), "Part-1")
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("Part-1", "bottom"), "base"
    )
    assembly.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 100])), "RP1"
    )
    assembly.add_constraint(
        fe.constraints.CoupleDefinition("Part-1", "top", "RP1"), "head"
    )
    assembly.add_load(fe.loads.BodyForceDefinition("Part-1", element), "body_force")

    options = fe.solver.StaticOptions(tolerance=1e-6, worker_devices=[device])
    controller = fe.FEAController(assembly, options)
    force = fe.loads.BodyForceParameters([9.8e-6, 0, 0])
    controller.solver.add_step(fe.WorkCondition(name, {"body_force": force}))
    controller.save_model(output / f"{name}.tfea")
    controller.solve()
    return save_result(output, name, controller, ["Part-1"], "RP1")


def main(
    models_dir: str = "example/models",
    output_dir: str = "build/example/output/element_test",
    device: str = "cpu",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.INFO, output / "element_test.log", logging.DEBUG)
    with (output / "element_results.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["element", "ux", "uy", "uz", "rx", "ry", "rz"])
        for element in ("C3D10", "C3D15", "C3D20", "C3D4", "C3D6", "C3D8"):
            print(f"Solving {element}")
            values = solve_element(Path(models_dir), output, device, element)
            if values:
                writer.writerow([element, *values])


if __name__ == "__main__":
    main(*sys.argv[1:])
