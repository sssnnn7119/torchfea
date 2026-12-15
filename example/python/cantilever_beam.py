"""Build a cantilever in torchfea_cad and solve for its tip deflection (mm, N, MPa)."""

import logging
import sys
from pathlib import Path

import torchfea as fe
from output import save_result
from torchfea_cad import CADHistory


def main(
    output_dir: str = "build/example/output/cantilever_beam",
    device: str = "cpu",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fe.enable_logging(logging.INFO, output / "cantilever.log", logging.DEBUG)

    # Center the cross section on the X axis.
    length, width, height = 100.0, 10.0, 10.0
    cad = CADHistory(mesh_size=4.0)
    cad.add_box(y=-width / 2, z=-height / 2, dx=length, dy=width, dz=height)
    cad.save(output / "cantilever.json")

    # TorchFEA promotes the CAD mesh from C3D4 to C3D10 when building the part.
    part: fe.PartDefinition = cad.mesh(order=2)
    steel = fe.materials.LinearElasticDefinition(
        fe.materials.LinearElasticParameters(E=210000.0, nu=0.3)
    )
    part.get_element("C3D4").add_material(steel, "steel")
    x = part.parameters.nodes[:, 0]
    part.add_node_set((x.abs() < 1e-8).nonzero().flatten(), "root")
    part.add_node_set(((x - length).abs() < 1e-8).nonzero().flatten(), "tip")

    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "beam")
    assembly.add_instance(fe.InstanceDefinition("beam"), "beam")
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("beam", "root"), "clamp"
    )

    # Transfer the end force through a rigid coupling to the entire tip face.
    assembly.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([length, 0, 0])), "RP"
    )
    assembly.add_constraint(
        fe.constraints.CoupleDefinition("beam", "tip", "RP"), "coupling"
    )
    assembly.add_load(fe.loads.ConcentrateForceDefinition("RP"), "tip_force")

    options = fe.solver.StaticOptions(worker_devices=[device])
    controller = fe.FEAController(assembly, options)
    force = fe.loads.ConcentrateForceParameters([0, 0, -100.0])
    controller.solver.add_step(fe.WorkCondition("cantilever", {"tip_force": force}))
    controller.save_model(output / "cantilever.tfea")
    controller.solve()
    tip = save_result(output, "cantilever", controller, ["beam"], "RP")
    if tip:
        print(f"Tip displacement Uz = {tip[2]:.6f} mm")


if __name__ == "__main__":
    main(*sys.argv[1:])
