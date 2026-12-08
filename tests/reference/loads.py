"""Compare load COO entries and autograd derivatives with the pinned Python implementation."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from static_assembly import Fixture, load_baseline


def reference(directory):
    load_baseline(directory)
    from torchfea.model import Assembly, Instance, Part, ReferencePoint
    from torchfea.model.boundarys import Boundary_Condition, Boundary_Condition_RP
    from torchfea.solver.static import StaticImplicitSolver
    from torchfea.model.elements import C3D4
    from torchfea.model.elements.materials import MooneyRivlin
    from torchfea.model.loads import Pressure, SingleDoFJoint, SphericalJoint, Spring_RP_Point, Spring_RP_RP

    a = Assembly()
    part = Part(torch.tensor([[1., 2., 3.], [2., 2., 3.], [1., 3., 3.], [1., 2., 4.]]))
    block = C3D4(torch.tensor([1]), torch.tensor([[0, 1, 2, 3]]))
    block.set_materials(MooneyRivlin(.6, .1, 4.5))
    part.add_element(block, "tet")
    part.add_surface_set("shell", [(torch.tensor([1]), side) for side in range(4)])
    a.add_part(part, "solid")
    a.add_instance(Instance("solid"), "ins")
    a.add_reference_point(ReferencePoint([0., 0., 0.]), "a")
    a.add_reference_point(ReferencePoint([1., 2., -.5]), "b")
    anchor = [.2, -.4, .7]
    a.add_load(Pressure("ins", "shell", 2.3), "pressure")
    a.add_load(Spring_RP_RP("a", "b", 2.1, 1.3), "pair")
    a.add_load(Spring_RP_Point("a", [1., 2., -.5], 1.7), "point")
    a.add_load(SphericalJoint("a", "b", anchor, 2.4), "ball")
    a.add_load(SingleDoFJoint("a", "b", anchor, [1., -.5, .2, .7, -.3, .4], 3.), "slider")
    a.initialize()
    a.get_load("pressure").continuation_factor = .35
    fixture = Fixture()

    def save(name, value):
        fixture.register_buffer(name, value.detach().clone(memory_format=torch.contiguous_format))

    for key in ["pressure", "pair", "point", "ball", "slider"]:
        load = a.get_load(key)
        masks = [np.zeros(size, dtype=bool) for size in a._RGC_size]
        save(key + "_mask", torch.from_numpy(np.concatenate([m.ravel() for m in load.set_required_DoFs(masks)])))
        parameter = load.k if key == "point" else load._parameters
        parameter.requires_grad_()
        for label in ["rest", "moving", "large"]:
            gc = torch.linspace(-.13, .29, 24) if label != "rest" else torch.zeros(24)
            if label == "large":
                gc[-3:] = torch.tensor([3.3, -.7, .8])
            gc.requires_grad_()
            rgc = a._GC2RGC(gc)
            prefix = key + "_" + label
            force_i, force_v, tangent_i, tangent_v = load.get_stiffness(rgc)
            for name, value in zip(("fi", "fv", "ki", "kv"), (force_i, force_v, tangent_i, tangent_v)):
                save(prefix + "_" + name, value)
            energy = load.get_potential_energy(rgc)
            save(prefix + "_energy", energy)
            grad_gc, grad_param = torch.autograd.grad(energy, (gc, parameter))
            save(prefix + "_grad_gc", grad_gc)
            save(prefix + "_grad_param", grad_param)
            only_i, only_v = load.get_stiffness(rgc, if_onlyforce=True)
            assert torch.equal(only_i, force_i) and torch.equal(only_v, force_v)
    # Both moving endpoints coincide with the fixed point.
    gc = torch.zeros(24)
    gc[12:15] = torch.tensor([1., 2., -.5])
    for key in ["pair", "point"]:
        entries = a.get_load(key).get_stiffness(a._GC2RGC(gc))
        assert entries[2].shape == (2, 0) and entries[1].count_nonzero() == 0
    # Supply the equivalent explicit length to the pinned version, whose setter clears the indices.
    initial_length = (a.get_reference_point("b").node - a.get_reference_point("a").node).norm().item()
    spring = Spring_RP_RP("a", "b", 1., initial_length)
    a.add_load(spring, "inferred")
    a.initialize()
    reference = a._GC2RGC(torch.zeros(24))
    rest = spring.get_stiffness(reference)
    save("inferred_length", spring.rest_length)
    save("inferred_ki", rest[2])
    save("inferred_kv", rest[3])
    length = torch.tensor(1.25, requires_grad=True)
    spring.rest_length = length
    spring.initialize(a)  # Repopulate the old version's indices before comparing the physics.
    updated = spring.get_stiffness(reference)
    save("updated_fv", updated[1])
    save("updated_kv", updated[3])
    updated_energy = spring.get_potential_energy(reference)
    save("updated_energy", updated_energy)
    save("updated_length_gradient", torch.autograd.grad(updated_energy, length)[0])
    a.delete_load("inferred")
    part.add_node_set("base", torch.tensor([0, 1, 2]))
    part.add_node_set("tip", torch.tensor([3]))
    a.add_boundary(Boundary_Condition("ins", "base"), "base")
    a.add_boundary(Boundary_Condition("ins", "tip", [0, 1]), "guide")
    a.add_boundary(Boundary_Condition_RP("a", [1, 2, 3, 4, 5]), "guide_a")
    a.add_boundary(Boundary_Condition_RP("b", [0, 1, 2, 3, 4]), "guide_b")
    a.get_load("pressure").pressure = .05
    a.initialize()
    solver = StaticImplicitSolver(initial_increment=.5)
    solver.initialize(a)
    result = solver.solve(need_jacobian=True)
    assert result.converged and a.assemble_force(GC=result.GC).abs().max() < 1e-6
    save("solution", result.GC)
    for key, jacobian in result.jacobian.items():
        save("jac_" + key, jacobian)
    torch.jit.script(fixture).save(str(directory / "loads.pt"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference(directory)
        subprocess.run([sys.argv[1], str(directory / "loads.pt")], check=True)
