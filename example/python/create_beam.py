"""Save a two-step CPU beam model in a single TorchFEA archive."""

import sys
from pathlib import Path

import torchfea as fe


def create_beam() -> fe.FEAController:
    """Build the beam and attach the preload and bending steps."""
    # Stack square cross sections along X, with the four nodes of each section in YZ order.
    nodes = [[x, y, z] for x in range(11) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    cells = [list(range(4 * i, 4 * i + 8)) for i in range(10)]
    steel = fe.materials.LinearElasticDefinition(
        fe.materials.LinearElasticParameters(E=210000.0, nu=0.3)
    )
    part = fe.PartDefinition(fe.PartParameters(nodes))
    part.add_element(fe.elements.C3D8Definition(cells, steel), "solid")
    part.add_node_set([0, 1, 2, 3], "root")

    assembly = fe.AssemblyDefinition()
    assembly.add_part(part, "beam")
    assembly.add_instance(fe.InstanceDefinition("beam"), "beam-1")
    assembly.add_boundary(
        fe.boundarys.BoundaryConditionDefinition("beam-1", "root"), "clamp"
    )
    assembly.add_load(fe.loads.BodyForceDefinition("beam-1", "solid"), "body")

    controller = fe.FEAController(
        assembly, fe.solver.StaticOptions(worker_devices=["cpu"])
    )
    controller.solver.add_step(
        fe.WorkCondition(
            "preload", {"body": fe.loads.BodyForceParameters([0, 0, -0.05])}
        )
    )
    controller.solver.add_step(
        fe.WorkCondition("bend", {"body": fe.loads.BodyForceParameters([0, 0, -0.1])}),
        parent="preload",
    )
    return controller


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "build/example/output/beam.tfea")
    path.parent.mkdir(parents=True, exist_ok=True)
    create_beam().save_model(path)
