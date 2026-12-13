"""Create a two-step CPU model for the standalone TorchFEA solver."""

import sys
from pathlib import Path

import torchfea as fe


def create_beam() -> fe.FEAController:
    # Stack square cross sections along X, with the four nodes of each section in YZ order.
    nodes = [[x, y, z] for x in range(11) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    cells = [list(range(4 * i, 4 * i + 8)) for i in range(10)]
    steel = fe.LinearElasticDefinition(fe.LinearElasticParameters(E=210000.0, nu=0.3))
    part = fe.PartDefinition(fe.PartParameters(nodes))
    part.add_element(fe.C3D8Definition(cells, steel), "solid")
    part.add_node_set([0, 1, 2, 3], "root")

    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "beam")
    assembly.add_instance(fe.InstanceDefinition("beam"), "beam-1")
    assembly.add_boundary(fe.BoundaryConditionDefinition("beam-1", "root"), "clamp")
    assembly.add_load(fe.BodyForceDefinition("beam-1", "solid"), "body")

    controller = fe.FEAController(assembly, fe.StaticOptions(worker_devices=["cpu"]))
    controller.solver.add_step(
        fe.WorkCondition("preload", {"body": fe.BodyForceParameters([0, 0, -0.05])})
    )
    controller.solver.add_step(
        fe.WorkCondition("bend", {"body": fe.BodyForceParameters([0, 0, -0.1])}),
        parent="preload",
    )
    return controller


if __name__ == "__main__":
    create_beam().save_model(Path(sys.argv[1] if len(sys.argv) > 1 else "beam.tfea"))
