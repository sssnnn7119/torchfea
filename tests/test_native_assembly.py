"""Assembly-level regressions for independently placed and coupled parts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torchfea as fe
from torchfea.model.assembly import Assembly

if TYPE_CHECKING:
    from torchfea.controller import FEAController
    from torchfea.model.assembly import WorkCondition
    from torchfea.model.elements.dimension3.tetrahedral import C3D4
    from torchfea.model.loads.pressure import Pressure
    from torchfea.model.part import Part
    from torchfea.solver.baseresult import BaseResult


def test_shared_part_coupling_adjoint_and_archive(tmp_path: Path) -> None:
    """
    Compares a shared-reference assembly with the original Python equilibrium and adjoint.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    controller: FEAController = fe.FEAController()
    assembly: Assembly
    assembly = controller.assembly = fe.Assembly()
    controller.solver = fe.solver.StaticImplicitSolver(tol_error=1e-12)
    part: Part = fe.Part(
        torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
    )
    block: C3D4 = fe.elements.C3D4(torch.tensor([45]), torch.tensor([[0, 1, 2, 3]]))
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

    identity: str = controller.model_hash
    result: BaseResult = controller.solve(torch.tensor([0.001, -0.002, 0.003]))
    assert result.model_hash == identity == controller.model_hash
    fields: list[torch.Tensor] = controller.GC2RGC(result.GC)
    assert len(fields) == 9
    torch.testing.assert_close(controller.RGC2GC(fields), result.GC)
    for field in fields[:2]:
        torch.testing.assert_close(field[3], fields[2][:3])

    def apply(assembly: Assembly, design: torch.Tensor) -> None:
        """
        Apply.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            design: Current values of the differentiable design variables.
        """
        assembly.get_load("force")._parameters = torch.stack(
            [design * 0, design * 0, design]
        )

    gradient: torch.Tensor = controller.solver.get_sensitivity(
        result, torch.tensor(0.02), apply, lambda result, _: result.GC[-1]
    )
    torch.testing.assert_close(
        gradient, torch.tensor(0.002228273489852024), atol=1e-13, rtol=1e-10
    )
    controller.save_model(tmp_path / "assembly.npz", if_save_source_code=False)
    restored: FEAController = fe.load_model(tmp_path / "assembly.npz")
    assert (
        restored.assembly.get_instance("A").part
        is restored.assembly.get_instance("B").part
    )
    torch.testing.assert_close(restored.solve().GC, result.GC, atol=1e-10, rtol=0)


def test_multi_part_import_and_independent_load_targets(tmp_path: Path) -> None:
    """
    Checks local label reuse, instance rotation, and part-only INP import.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    text: str = Path(__file__).with_name("pressure_tetra.inp").read_text()
    part: str
    materials: str
    part, materials = text.split("*Material,", 1)
    source: str = (
        part + part.replace("name=Tet", "name=Second") + "*Material," + materials
    )
    path: Path = tmp_path / "two.inp"
    path.write_text(source)
    controller: FEAController = fe.FEAController.from_inp(path)
    for name in ("Tet", "Second"):
        controller.fix_nodes(name, "Fixed")
    controller.add_pressure("Tet", "Loaded", 0.003)
    result: BaseResult = controller.solve(tolerance=1e-12)
    assert result.converged
    assert result.GC[:3].count_nonzero() == 0
    assert result.GC[5] < 0

    editable: Assembly = fe.from_inp(
        fe.FEA_INP.from_text(source), create_instance=False
    ).assembly
    assert not editable._instances
    editable.add_instance(
        fe.Instance("Tet", [2.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]), "placed"
    )
    torch.testing.assert_close(
        editable.get_instance("placed").nodes[1], torch.tensor([2.0, 1.0, 0.0])
    )


def test_pressure_object_uses_instance_offset_and_analytic_tangent() -> None:
    """Compares a placed face's force and COO tangent with derivatives of its original scalar work."""
    source: Path = Path(__file__).with_name("pressure_tetra.inp")
    assembly: Assembly = fe.from_inp(fe.FEA_INP.from_text(source.read_text())).assembly
    assembly.add_instance(fe.Instance("Tet", [2.0, 1.0, 0.5]), "extra")
    load: Pressure = fe.loads.Pressure("extra", "Loaded", 0.3)
    assembly.add_load(load, "p")
    assembly.initialize()
    state: torch.Tensor = (
        torch.arange(24, dtype=torch.float64) / 10000
    ).requires_grad_()
    fields: list[torch.Tensor] = assembly._GC2RGC(state)
    work: torch.Tensor = load.get_potential_energy(fields)
    direct: torch.Tensor = torch.autograd.grad(work, state, create_graph=True)[0]
    rows: torch.Tensor
    forces: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor
    rows, forces, indices, values = load.get_stiffness(fields)
    force: torch.Tensor = torch.zeros_like(state).index_add(0, rows, forces)
    tangent: torch.Tensor = torch.sparse_coo_tensor(
        indices, values, (24, 24)
    ).to_dense()
    torch.testing.assert_close(force, direct)
    direction: torch.Tensor = torch.linspace(-0.2, 0.4, 24)
    torch.testing.assert_close(
        tangent @ direction, torch.autograd.grad(direct @ direction, state)[0]
    )
    assert rows.min() >= 12


def test_instance_work_conditions_preserve_coordinate_segments() -> None:
    """Disabling solid stiffness keeps its node sets available to independently enabled objects."""
    source: Path = Path(__file__).with_name("pressure_tetra.inp")
    assembly: Assembly = fe.from_inp(fe.FEA_INP.from_text(source.read_text())).assembly
    assembly.add_instance(fe.Instance("Tet", [2, 0, 0]), "extra")
    assembly.add_load(fe.loads.Pressure("extra", "Loaded", 0.03), "pressure")
    assembly.add_boundary(fe.boundarys.Boundary_Condition("extra", "Fixed"), "fixed")
    assembly.initialize()
    original: WorkCondition = assembly.get_work_conditions()
    conditions: WorkCondition = assembly.get_work_conditions()
    conditions.ins_enabled["extra"] = False
    conditions.load_enabled["pressure"] = False
    assembly.set_work_conditions(conditions)
    assert assembly._GC.numel() == 12
    fields: list[torch.Tensor] = assembly._GC2RGC(assembly._GC)
    assert fields[1].shape == (4, 3)
    conditions.load_enabled["pressure"] = True
    assembly.set_work_conditions(conditions)
    assert assembly._GC.numel() == 15
    residual: torch.Tensor
    residual, _, _ = assembly.assemble_Stiffness_Matrix(GC=assembly._GC)
    assert residual[-1].abs() > 0
    assembly.set_work_conditions(original)
    assert assembly.get_instance("extra").enabled
