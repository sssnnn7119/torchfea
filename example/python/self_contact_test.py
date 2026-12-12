"""Inflate one actuator with independent self-contact on four surfaces."""

import logging
import sys
from pathlib import Path

import torchfea as fe
from output import save_result


def main(
    path: str = "example/models/self_contact_c3d4.inp",
    output_dir: str = "build/example/output/self_contact_test",
    device: str = "cpu",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.INFO, output / "self_contact_test.log", logging.DEBUG)

    part = fe.FeaInp.from_inp(path).to_part("final_model")
    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "final_model")
    assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model")
    assembly.add_boundary(
        fe.BoundaryConditionDefinition("final_model", "surface_0_Bottom"), "base"
    )
    assembly.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 70])), "RP1"
    )
    assembly.add_constraint(
        fe.CoupleDefinition("final_model", "surface_0_Head", "RP1"), "head"
    )
    assembly.add_load(fe.PressureDefinition("final_model", "surface_1_All"), "pressure")

    parameters: dict[str, fe.LoadParameters] = {"pressure": fe.PressureParameters(0.06)}
    for i in range(4):
        name = f"self_contact_{i}"
        assembly.add_load(
            fe.ContactSelfDefinition("final_model", f"surface_{i}_All"), name
        )
        parameters[name] = fe.ContactSelfParameters(1e-5, 40, -0.8, -0.85, 1.5, 0.9)

    options = fe.StaticOptions(tolerance=1e-3, worker_devices=[device])
    controller = fe.FEAController(assembly, options)
    controller.solver.add_step(fe.WorkCondition("self_contact", parameters))
    controller.save_model(output / "self_contact.tfea")
    controller.solve()
    save_result(output, "self_contact", controller, ["final_model"], "RP1")


if __name__ == "__main__":
    main(*sys.argv[1:])
