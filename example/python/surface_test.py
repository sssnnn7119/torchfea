"""Apply pressure to a quadrilateral surface on a translated C3D8 block."""

import logging
import sys
from pathlib import Path

from output import save_result

import torchfea as fe


def main(
    path: str = "example/models/surface_c3d8.inp",
    output_dir: str = "build/example/output/surface_test",
    device: str = "cpu",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.INFO, output / "surface_test.log", logging.DEBUG)

    deck = fe.FeaInp.from_inp(path)
    assembly = fe.AssemblyDefinition()
    assembly.add_part(deck.to_part("final_model"), "final_model")
    assembly.add_part(deck.to_part("Part-2"), "Part-2")
    assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model")
    placement = fe.InstanceParameters(translation=[40, 0, 0])
    assembly.add_instance(fe.InstanceDefinition("Part-2", placement), "Part-2")
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("final_model", "surface_0_Bottom"),
        "base",
    )
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("Part-2", "fix"), "fixed_block"
    )
    assembly.add_load(
        fe.loads.PressureDefinition("Part-2", "surfacepressure"), "pressure"
    )

    options = fe.solver.StaticOptions(tolerance=1e-3, worker_devices=[device])
    controller = fe.FEAController(assembly, options)
    controller.solver.add_step(
        fe.WorkCondition("surface", {"pressure": fe.loads.PressureParameters(0.0005)})
    )
    controller.save_model(output / "surface.tfea")
    controller.solve()
    save_result(output, "surface", controller, ["Part-2"])


if __name__ == "__main__":
    main(*sys.argv[1:])
