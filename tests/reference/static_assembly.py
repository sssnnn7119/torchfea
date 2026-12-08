"""Compare static assembly, continuation and load derivatives against the pinned Python kernel."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import torch

from solid_elements import Fixture, REVISION


def load_baseline(directory):
    archive = directory / "static.tar"
    paths = [
        "src/torchfea/model", "src/torchfea/interfaces.py", "src/torchfea/model_hash.py", "src/torchfea/utils",
        "src/torchfea/solver/basesolver.py", "src/torchfea/solver/baseresult.py",
        "src/torchfea/solver/sparse_solver.py", "src/torchfea/solver/static",
    ]
    subprocess.run(["git", "archive", f"--output={archive}", REVISION, *paths],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    for package in ("torchfea", "torchfea/solver"):
        (directory / "src" / package / "__init__.py").touch()
    sys.path.insert(0, str(directory / "src"))
    torch.set_default_dtype(torch.float64)


def reference(directory):
    load_baseline(directory)
    from torchfea.model import Assembly, Part, Instance, ReferencePoint
    from torchfea.model.boundarys import Boundary_Condition, Boundary_Condition_RP
    from torchfea.model.constraints import Couple
    from torchfea.model.elements import C3D4
    from torchfea.model.elements.materials import MooneyRivlin
    from torchfea.model.loads import BodyForce, Concentrate_Force, Moment, Penalty_DoF
    from torchfea.solver.static import StaticImplicitSolver

    a = Assembly()
    part = Part(torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]))
    block = C3D4(torch.tensor([1]), torch.tensor([[0, 1, 2, 3]]))
    block.set_materials(MooneyRivlin(0.6, 0.1, 4.5))
    part.add_element(block, "tet")
    part.add_node_set("base", torch.tensor([0, 1, 2]))
    part.add_node_set("tip", torch.tensor([3]))
    a.add_part(part, "solid")
    a.add_instance(Instance("solid", [0.1, 0.2, 0.3], [0., 0., 0.25]), "ins")
    a.add_reference_point(ReferencePoint([0.15, 0.18, 1.3]), "rp")
    a.add_constraint(Couple("ins", "tip", "rp"), "couple")
    a.add_boundary(Boundary_Condition("ins", "base"), "base")
    a.add_boundary(Boundary_Condition_RP("rp", [0, 1, 3, 4]), "guide")
    a.add_load(Concentrate_Force("rp", [0., 0., 0.015]), "force")
    a.add_load(Moment("rp", [0., 0., 0.0001]), "moment")
    a.add_load(BodyForce("ins", "tet", [0., 0., -0.001]), "body")
    a.add_load(Penalty_DoF("rp", 5, 0., 0.9, "rp"), "penalty")
    a.initialize()
    gc = torch.tensor([0.02, 0.03], requires_grad=True)
    rgc = a._GC2RGC(gc)
    R0, Ki0, Kv0 = a._assemble_generalized_Matrix(rgc)
    R, Ki, Kv = a.assemble_Stiffness_Matrix(GC=gc)
    energy = a._total_Potential_Energy(GC=gc)
    data = dict(gc=gc, mask=a._RGC_remain_index_flatten, starts=torch.tensor(a._RGC_list_indexStart),
                gc_starts=torch.tensor(a._GC_list_indexStart), instance_nodes=a.get_instance("ins").nodes,
                R0=R0, Ki0=Ki0, Kv0=Kv0, R=R, Ki=Ki, Kv=Kv, force=a.assemble_force(GC=gc),
                energy=energy, grad=torch.autograd.grad(energy, gc)[0], rebuilt=a._RGC2GC(rgc))
    for i, value in enumerate(rgc):
        data[f"rgc{i}"] = value
    wc = a.get_work_conditions()
    wc.load_enabled["moment"] = False
    a.set_work_conditions(wc)
    data["disabled"] = a.assemble_force(GC=gc)
    wc.load_enabled["moment"] = True
    a.set_work_conditions(wc)
    solver = StaticImplicitSolver(initial_increment=0.5)
    solver.initialize(a)
    result = solver.solve(need_jacobian=True)
    assert result.converged
    data["solution"] = result.GC
    for key, jac in result.jacobian.items():
        data[f"jac_{key}"] = jac
    design = torch.tensor([0.6]).sqrt()

    def apply(assembly, design_leaf):
        assembly.get_part("solid").elems["tet"].materials["material-0"].c10 = design_leaf.square()

    def objective(state, assembly):
        c10 = assembly.get_part("solid").elems["tet"].materials["material-0"].c10
        return state.GC.square().sum() + 0.2 * c10.sum()

    data["sensitivity"] = solver.get_sensitivity(result, design, apply, objective)
    data["jac_sensitivity"] = solver.get_jacobian_sensitivity(
        result, design, ["force"], apply,
        lambda state, assembly: objective(state, assembly) + state.jacobian["force"].square().sum(),
    )
    second_condition = a.get_work_conditions()
    second_condition.load_info["force"] = torch.tensor([0., 0., 0.008])
    a.set_work_conditions(second_condition)
    second = solver.solve(need_jacobian=True)
    data["multistep"] = solver.get_jacobian_sensitivity_multistep(
        [result, second], design, ["force"], apply,
        lambda states, assembly: (states[0].jacobian["force"] - 0.4 * states[1].jacobian["force"]).square().sum()
        + states[0].GC.sum() + 0.3 * states[1].GC.square().sum(),
    )
    stopped_solver = StaticImplicitSolver(maximum_iteration=0, initial_increment=0.5, maximum_cutbacks=2)
    stopped_solver.initialize(a)
    initial = torch.zeros_like(second.GC)
    stopped = stopped_solver.solve(GC0=initial)
    assert not stopped.converged
    data["cutback_solution"] = stopped.GC
    data["cutback_factor"] = torch.as_tensor(a.get_load("force").continuation_factor)
    fixture = Fixture()
    for key, value in data.items():
        fixture.register_buffer(key, value.detach().contiguous())
    torch.jit.script(fixture).save(str(directory / "static.pt"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference(directory)
        subprocess.run([sys.argv[1], str(directory / "static.pt")], check=True)
