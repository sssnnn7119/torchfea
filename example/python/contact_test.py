"""Inflate the tetrahedral actuator against a rotated hexahedral block."""

import logging
import sys
from pathlib import Path

from output import save_result

import torchfea as fe


def main(
    path: str = "example/models/contact_c3d4_c3d8.inp",
    output_dir: str = "build/example/output/contact_test",
    device: str = "cpu",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.INFO, output / "contact_test.log", logging.DEBUG)

    deck = fe.FeaInp.from_inp(path)
    assembly = fe.AssemblyDefinition()
    assembly.add_part(deck.to_part("final_model"), "final_model")
    assembly.add_part(deck.to_part("Part-2"), "Part-2")
    assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model")
    placement = fe.InstanceParameters(translation=[0, 0, 40], rotation=[0, 0, 0.1])
    assembly.add_instance(fe.InstanceDefinition("Part-2", placement), "Part-2")

    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("final_model", "surface_0_Bottom"),
        "base",
    )
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("Part-2", "fix"), "fixed_block"
    )
    assembly.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 80])), "RP1"
    )
    assembly.add_constraint(
        fe.constraints.CoupleDefinition("final_model", "surface_0_Head", "RP1"), "head"
    )
    assembly.add_load(
        fe.loads.PressureDefinition("final_model", "surface_1_All"), "pressure"
    )
    assembly.add_load(
        fe.loads.ContactDefinition(
            "final_model", "Part-2", "surface_0_All", "surfaceblock"
        ),
        "contact",
    )

    options = fe.solver.StaticOptions(tolerance=1e-3, worker_devices=[device])
    controller = fe.FEAController(assembly, options)
    step = fe.WorkCondition(
        "contact",
        {
            "pressure": fe.loads.PressureParameters(0.02),
            "contact": fe.loads.ContactParameters(1e-5, 40, -0.4, -0.85, 1.5, 0.9),
        },
    )
    controller.solver.add_step(step)
    controller.save_model(output / "contact.tfea")
    controller.solve()
    save_result(output, "contact", controller, ["final_model", "Part-2"], "RP1")


if __name__ == "__main__":
    main(*sys.argv[1:])
