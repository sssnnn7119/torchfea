"""Assembly-level regressions for independently placed and coupled parts."""

from pathlib import Path

import numpy as np
import torch

import torchfea as fe


def test_shared_part_coupling_adjoint_and_archive(tmp_path):
    """Compares a shared-reference assembly with the original Python equilibrium and adjoint."""
    controller = fe.FEAController()
    assembly = controller.assembly = fe.Assembly()
    controller.solver = fe.solver.StaticImplicitSolver(tol_error=1e-12)
    part = fe.Part(
        torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
    )
    block = fe.elements.C3D4(torch.tensor([45]), torch.tensor([[0, 1, 2, 3]]))
    block.set_materials(fe.materials.LinearElastic(1000.0, 0.3))
    part.add_element(block, "solid")
    part.add_node_set("base", np.array([0, 1, 2]))
    part.add_node_set("tip", np.array([3]))
    assembly.add_part(part, "part")
    for name, translation in [("B", [1.0, 0.0, 0.0]), ("A", [0.0, 0.0, 0.0])]:
        assembly.add_instance(fe.Instance("part", translation=translation), name)
        assembly.add_boundary(fe.boundarys.Boundary_Condition(name, "base"), name)
        assembly.add_constraint(fe.constraints.Couple(name, "tip", "rp"), name)
    assembly.add_reference_point(fe.ReferencePoint([0.5, 0.0, 1.0]), "rp")
    assembly.add_boundary(
        fe.boundarys.Boundary_Condition_RP("rp", [3, 4, 5]), "rotation"
    )
    assembly.add_load(fe.loads.Concentrate_Force("rp", [0.0, 0.0, 0.02]), "force")

    identity = controller.model_hash
    result = controller.solve(torch.tensor([0.001, -0.002, 0.003]))
    assert result.model_hash == identity == controller.model_hash
    fields = controller.GC2RGC(result.GC)
    assert len(fields) == 9
    torch.testing.assert_close(controller.RGC2GC(fields), result.GC)
    for field in fields[:2]:
        torch.testing.assert_close(field[3], fields[2][:3])

    def apply(assembly, design):
        assembly.get_load("force")._parameters = torch.stack(
            [design * 0, design * 0, design]
        )

    gradient = controller.solver.get_sensitivity(
        result, torch.tensor(0.02), apply, lambda result, _: result.GC[-1]
    )
    torch.testing.assert_close(
        gradient, torch.tensor(0.002228273489852024), atol=1e-13, rtol=1e-10
    )
    controller.save_model(tmp_path / "assembly.npz", if_save_source_code=False)
    restored = fe.load_model(tmp_path / "assembly.npz")
    assert (
        restored.assembly.get_instance("A").part
        is restored.assembly.get_instance("B").part
    )
    torch.testing.assert_close(restored.solve().GC, result.GC, atol=1e-10, rtol=0)


def test_multi_part_import_and_independent_load_targets(tmp_path):
    """Checks local label reuse, instance rotation, and part-only INP import."""
    text = Path(__file__).with_name("pressure_tetra.inp").read_text()
    part, materials = text.split("*Material,", 1)
    source = part + part.replace("name=Tet", "name=Second") + "*Material," + materials
    path = tmp_path / "two.inp"
    path.write_text(source)
    controller = fe.FEAController.from_inp(path)
    for name in ("Tet", "Second"):
        controller.fix_nodes(name, "Fixed")
    controller.add_pressure("Tet", "Loaded", 0.003)
    result = controller.solve(tolerance=1e-12)
    assert result.converged
    assert result.GC[:3].count_nonzero() == 0
    assert result.GC[5] < 0

    editable = fe.from_inp(fe.FEA_INP.from_text(source), create_instance=False).assembly
    assert not editable._instances
    editable.add_instance(
        fe.Instance("Tet", [2.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]), "placed"
    )
    torch.testing.assert_close(
        editable.get_instance("placed").nodes[1], torch.tensor([2.0, 1.0, 0.0])
    )


def test_pressure_object_uses_instance_offset_and_analytic_tangent():
    """Compares a placed face's force and COO tangent with derivatives of its original scalar work."""
    source = Path(__file__).with_name("pressure_tetra.inp")
    assembly = fe.from_inp(fe.FEA_INP.from_text(source.read_text())).assembly
    assembly.add_instance(fe.Instance("Tet", [2.0, 1.0, 0.5]), "extra")
    load = fe.loads.Pressure("extra", "Loaded", 0.3)
    assembly.add_load(load, "p")
    assembly.initialize()
    state = (torch.arange(24, dtype=torch.float64) / 10000).requires_grad_()
    fields = assembly._GC2RGC(state)
    work = load.get_potential_energy(fields)
    direct = torch.autograd.grad(work, state, create_graph=True)[0]
    rows, forces, indices, values = load.get_stiffness(fields)
    force = torch.zeros_like(state).index_add(0, rows, forces)
    tangent = torch.sparse_coo_tensor(indices, values, (24, 24)).to_dense()
    torch.testing.assert_close(force, direct)
    direction = torch.linspace(-0.2, 0.4, 24)
    torch.testing.assert_close(
        tangent @ direction, torch.autograd.grad(direct @ direction, state)[0]
    )
    assert rows.min() >= 12


def test_instance_work_conditions_preserve_coordinate_segments():
    """Disabling solid stiffness keeps its node sets available to independently enabled objects."""
    source = Path(__file__).with_name("pressure_tetra.inp")
    assembly = fe.from_inp(fe.FEA_INP.from_text(source.read_text())).assembly
    assembly.add_instance(fe.Instance("Tet", [2, 0, 0]), "extra")
    assembly.add_load(fe.loads.Pressure("extra", "Loaded", 0.03), "pressure")
    assembly.add_boundary(fe.boundarys.Boundary_Condition("extra", "Fixed"), "fixed")
    assembly.initialize()
    original = assembly.get_work_conditions()
    conditions = assembly.get_work_conditions()
    conditions.ins_enabled["extra"] = False
    conditions.load_enabled["pressure"] = False
    assembly.set_work_conditions(conditions)
    assert assembly._GC.numel() == 12
    fields = assembly._GC2RGC(assembly._GC)
    assert fields[1].shape == (4, 3)
    conditions.load_enabled["pressure"] = True
    assembly.set_work_conditions(conditions)
    assert assembly._GC.numel() == 15
    residual, _, _ = assembly.assemble_Stiffness_Matrix(GC=assembly._GC)
    assert residual[-1].abs() > 0
    assembly.set_work_conditions(original)
    assert assembly.get_instance("extra").enabled
