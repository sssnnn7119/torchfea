"""Compare native contact with the pinned Gaussian-patch cases, including higher derivatives."""
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import torch

from solid_elements import Fixture, REVISION
from static_assembly import load_baseline


def equilibrium(fixture):
    from torchfea.model import Assembly, Instance, Part
    from torchfea.model.boundarys import Boundary_Condition
    from torchfea.model.elements import C3D4
    from torchfea.model.elements.materials import MooneyRivlin
    from torchfea.model.loads import Contact
    from torchfea.solver.static import StaticImplicitSolver

    a = Assembly()
    for name, nodes in [
        ("upper", [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        ("lower", [[0., 0., -.3], [0., 1., -.3], [1., 0., -.3], [0., 0., -1.3]]),
    ]:
        part = Part(torch.tensor(nodes))
        tet = C3D4(torch.tensor([13]), torch.tensor([[0, 1, 2, 3]]))
        tet.set_materials(MooneyRivlin(.6, .1, 4.5))
        part.add_element(tet, "volume")
        part.add_surface_set("face", [(torch.tensor([13]), 0)])
        part.add_node_set("fixed", torch.tensor([1, 2, 3] if name == "upper" else [0, 1, 2, 3]))
        part.add_node_set("tip", torch.tensor([0]))
        a.add_part(part, name)
        a.add_instance(Instance(name), name)
    a.add_load(Contact("upper", "lower", "face", "face", .04, 4.), "contact")
    for name in ["upper", "lower"]:
        a.add_boundary(Boundary_Condition(name, "fixed"), name)
    a.add_boundary(Boundary_Condition("upper", "tip", [0, 1]), "guide")
    a.initialize()
    solver = StaticImplicitSolver(tol_error=1e-10)
    solver.initialize(a)
    result = solver.solve(need_jacobian=True)
    assert result.converged and a.assemble_force(GC=result.GC).abs().max() < 1e-6
    fixture.register_buffer("solution", result.GC.detach().clone())
    fixture.register_buffer("load_jacobian", result.jacobian["contact"].detach().clone())

    def apply(assembly, design):
        assembly.get_load("contact").penalty_distance_f = design.square()

    sensitivity = solver.get_sensitivity(result, torch.tensor(.2), apply,
                                         lambda state, assembly: state.GC.sum())
    fixture.register_buffer("sensitivity", sensitivity.detach().clone())
    # Independent reference: solve a fresh equilibrium and recompute all six Jacobian columns
    # at each perturbed design value. The baseline adjoint mutates tensors saved for backward.
    def solve_at(design, rate):
        load = a.get_load("contact")
        load._parameters = load._parameters.detach().clone()
        load.penalty_factor_f = rate
        load.penalty_distance_f = design**2 * rate / 4.
        a.initialize()
        solver.initialize(a)
        perturbed = solver.solve(need_jacobian=True)
        assert perturbed.converged
        return perturbed.GC, perturbed.jacobian["contact"]

    def objectives(design):
        u1, j1 = solve_at(design, 4.)
        u2, j2 = solve_at(design, 5.5)
        return torch.stack((u1.sum() + j1.square().sum(),
                            u1.sum() + .3 * u2.sum() + (j1 - .4 * j2).square().sum()))

    differences = torch.stack([(objectives(.2 + h) - objectives(.2 - h)) / (2 * h)
                               for h in (6e-5, 3e-5)])
    torch.testing.assert_close(differences[0], differences[1], rtol=5e-6, atol=1e-9)
    fixture.register_buffer("jac_sensitivity_fd", differences)


def reference(directory):
    load_baseline(directory)
    from torchfea.model.loads import Contact, ContactSelf

    path = "benchmarks/_contact_cases.py"
    module = directory / "contact_cases.py"
    module.write_bytes(subprocess.check_output(["git", "show", f"{REVISION}:{path}"],
                                              cwd=Path(__file__).resolve().parents[2]))
    make_case = runpy.run_path(str(module))["make_case"]
    fixture = Fixture()
    cases = [
        (False, "T3", "T6", 3, .3, .8, .04),
        (False, "Q4", "Q8", 2, .3, .8, .04),
        (True, "T6", "T6", 2, .3, .8, .04),
        (True, "Q8", "Q8", 2, .3, .8, .04),
        (True, "T3", "T3", 9, .3, 0., .04),
        (False, "T3", "T3", 17, 2., 0., .04),
        (True, "T3", "T3", 2, 20., 0., .04),
        (True, "T3", "T3", 2, .3, 0., 1e-16),
        (False, "T3", "T3", 2, .3, 0., 1e-16),
    ]
    for i, (self_contact, first, second, count, gap, angle, amplitude) in enumerate(cases):
        def save(name, tensor):
            fixture.register_buffer(f"case{i}_{name}", tensor.detach().contiguous().clone())

        case = make_case(ContactSelf if self_contact else Contact, elements=count, surface=first,
                         second_surface=second, self_contact=self_contact, angle=angle, gap=gap,
                         curved=True, requires_grad=True)
        load = case.load
        load.pair_batch_size = 2
        load.penalty_distance_f = amplitude
        load._parameters.requires_grad_()
        instances = [case.assembly.first] if self_contact else [case.assembly.first, case.assembly.second]
        save("self", torch.tensor(self_contact))
        save("params", load._parameters)
        rgc = []
        for j, instance in enumerate(instances):
            save(f"nodes{j}", instance.nodes)
            save(f"elems{j}", instance.surfaces.surface._elems)
            q = (.004 * torch.arange(instance.nodes.numel()).sin()).reshape_as(instance.nodes).requires_grad_()
            rgc.append(q)
            save(f"q{j}", q)
        inputs = [*rgc, load._parameters, *(instance.nodes for instance in instances)]
        energy = load.get_potential_energy(rgc)
        save("energy", energy)
        gradient = torch.autograd.grad(energy, inputs, create_graph=True, allow_unused=True)
        for j, g in enumerate(gradient):
            save(f"energy_grad{j}", torch.zeros_like(inputs[j]) if g is None else g)
        direction = torch.linspace(-.2, .7, rgc[0].numel()).reshape_as(rgc[0])
        hvp = torch.autograd.grad((gradient[0] * direction).sum(), rgc[0], allow_unused=True)[0]
        save("hvp", torch.zeros_like(rgc[0]) if hvp is None else hvp)
        entries = load.get_stiffness(rgc)
        save("pairs", load._point_pairs)
        for key, value in zip(("fi", "fv", "ki", "kv"), entries):
            save(key, value)
        if entries[1].numel():
            loss = entries[1].dot(torch.linspace(-.3, .7, entries[1].numel()))
            loss += .1 * entries[3].dot(torch.linspace(.8, -.6, entries[3].numel()))
            for j, g in enumerate(torch.autograd.grad(loss, inputs)):
                save(f"response_grad{j}", g)
    fixture.register_buffer("count", torch.tensor(len(cases)))
    equilibrium(fixture)
    torch.jit.script(fixture).save(str(directory / "contact.pt"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference(directory)
        subprocess.run([sys.argv[1], str(directory / "contact.pt")], check=True)
