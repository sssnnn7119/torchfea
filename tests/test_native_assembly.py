"""Assembly-level regressions for independently placed and coupled parts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torchfea as fe
from torchfea import _native
from torchfea.model.assembly import Assembly
from torchfea.utils.rotation import Rotation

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
        assembly.get_load("force").parameters = torch.stack(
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
    restored_part = restored.assembly.get_part("part")
    assert restored.assembly.get_instance("A").part is restored_part
    assert restored.assembly.get_instance("B").part is restored_part
    assert restored.assembly.get_RGC_offsets() == []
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
    assert not editable.get_instances()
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
    energy = assembly.get_potential_energy(GC=state)
    residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    tangent = torch.sparse_coo_tensor(indices, values, (24, 24)).to_dense()
    load.parameters = 0.0
    work = energy - assembly.get_potential_energy(GC=state)
    baseline, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    tangent -= torch.sparse_coo_tensor(indices, values, (24, 24)).to_dense()

    force = residual - baseline
    direct = torch.autograd.grad(work, state, create_graph=True)[0]
    torch.testing.assert_close(force, direct)
    direction = torch.linspace(-0.2, 0.4, 24)
    torch.testing.assert_close(
        tangent @ direction, torch.autograd.grad(direct @ direction, state)[0]
    )
    assert force[:12].count_nonzero() == 0 and force[12:].count_nonzero() > 0


def test_instance_work_conditions_preserve_coordinate_segments() -> None:
    """Disabling solid stiffness keeps its node sets available to independently enabled objects."""
    source: Path = Path(__file__).with_name("pressure_tetra.inp")
    assembly: Assembly = fe.from_inp(fe.FEA_INP.from_text(source.read_text())).assembly
    extra = fe.Instance("Tet", [2, 0, 0])
    extra.enabled = None
    assembly.add_instance(extra, "extra")
    assembly.add_load(fe.loads.Pressure("extra", "Loaded", 0.03), "pressure")
    assembly.add_boundary(fe.boundarys.Boundary_Condition("extra", "Fixed"), "fixed")
    assembly.initialize()
    original: WorkCondition = assembly.get_work_conditions()
    assert original.ins_enabled["extra"] is True
    conditions: WorkCondition = fe.WorkCondition()
    conditions.ins_enabled["extra"] = False
    conditions.load_enabled["pressure"] = False
    assembly.set_work_conditions(conditions)
    assert assembly.get_GC().numel() == 12
    assert [mask.count_nonzero().item() for mask in assembly.get_retained_dofs()] == [
        12,
        0,
        0,
        0,
    ]
    fields: list[torch.Tensor] = assembly.get_RGC(assembly.get_GC())
    assert fields[1].shape == (4, 3)
    conditions.load_enabled["pressure"] = True
    assembly.set_work_conditions(conditions)
    assert assembly.get_GC().numel() == 15
    assert [mask.count_nonzero().item() for mask in assembly.get_retained_dofs()] == [
        12,
        3,
        0,
        0,
    ]
    residual: torch.Tensor
    residual, _, _ = assembly.assemble_Stiffness_Matrix(GC=assembly.get_GC())
    assert residual[-1].abs() > 0
    assembly.set_work_conditions(original)
    assert assembly.get_instance("extra").enabled


@pytest.mark.parametrize("first_enabled", [False, True])
def test_rotated_instance_response_uses_its_rgc_segment(first_enabled: bool) -> None:
    """Checks the local solid response when two differently placed instances share a part."""
    source = Path(__file__).with_name("pressure_tetra.inp").read_text()
    assembly = fe.from_inp(fe.FEA_INP.from_text(source), create_instance=False).assembly
    first = fe.Instance("Tet", translation=[2.0, 0.0, 0.0])
    first.enabled = first_enabled
    assembly.add_instance(first, "A")
    placed = fe.Instance(
        "Tet", translation=[3.0, 1.0, 0.4], rotation=[0.1, -0.2, 0.3]
    )
    assembly.add_instance(placed, "second placement")
    pressure = fe.loads.Pressure("A", "Loaded", 0.02)
    assembly.add_load(pressure, "pressure")
    assembly.initialize()

    state = (0.008 * torch.sin(torch.arange(assembly.get_GC().numel()) * 1.2)).requires_grad_()
    direction = torch.linspace(-0.4, 0.5, state.numel())
    energy = assembly.get_potential_energy(GC=state)
    residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    tangent = torch.sparse_coo_tensor(
        indices, values, (state.numel(), state.numel()), check_invariants=True
    ).to_dense()
    (gradient,) = torch.autograd.grad(energy, state, create_graph=True)
    (tangent_action,) = torch.autograd.grad(gradient @ direction, state)
    torch.testing.assert_close(assembly.assemble_force(GC=state), gradient)
    torch.testing.assert_close(residual, gradient)
    torch.testing.assert_close(tangent @ direction, tangent_action)

    pressure.parameters = 0.0
    strain_energy = assembly.get_potential_energy(GC=state)
    rgc = assembly.get_RGC(state)
    element_energy = placed.potential_energy(rgc)
    if first_enabled:
        element_energy = element_energy + first.potential_energy(rgc)
    torch.testing.assert_close(strain_energy, element_energy)
    pressure_dofs = assembly.get_retained_dofs()[0].count_nonzero().item()
    assert pressure_dofs > 0 and residual[:pressure_dofs].count_nonzero() > 0
    assert tangent[:pressure_dofs, pressure_dofs:].count_nonzero() == 0


def test_assembly_evaluates_the_supplied_redundant_coordinates() -> None:
    """Keep explicitly supplied constrained entries when assembling a response."""
    model = fe.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    model.fix_nodes("Tet", "Fixed")
    assembly = model.assembly
    assembly.initialize()
    GC = assembly.get_GC()
    RGC = assembly.get_RGC(GC)
    RGC[0][1, 0] = 0.1

    torch.testing.assert_close(assembly.get_GC(RGC), GC)
    force = assembly.assemble_force(RGC=RGC)
    residual, _, _ = assembly.assemble_Stiffness_Matrix(RGC=RGC)
    torch.testing.assert_close(residual, force)
    assert not torch.allclose(force, assembly.assemble_force(GC=GC))
    assert assembly.get_potential_energy(RGC=RGC) > assembly.get_potential_energy(GC=GC)


def test_live_native_fields_and_independent_solver_snapshot() -> None:
    """Check that both bindings edit the same definition and numerical snapshots retain solved values."""
    model: FEAController = fe.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    assembly: Assembly = model.assembly
    pressure: Pressure = fe.loads.Pressure("Tet", "Loaded", 0.03)
    assembly.add_load(pressure, "p")
    boundary: fe.boundarys.Boundary_Condition = fe.boundarys.Boundary_Condition(
        "Tet", "Fixed", [0, 1]
    )
    assembly.add_boundary(boundary, "fixed")
    assembly.get_boundary("fixed").indexDoF.append(2)
    assert assembly._kernel.registry("boundary").get("fixed").get("indexDoF") == [
        0,
        1,
        2,
    ]

    part: Part = assembly.get_part("Tet")
    block: C3D4 = part.elems["C3D4"]
    native_block: torch.ScriptObject = (
        assembly._kernel.registry("part").get("Tet").children("elems").get("C3D4")
    )
    assert native_block.get("_elems").data_ptr() == block._elems.data_ptr()
    material_name: str = next(iter(block.materials))
    assert (
        native_block.children("materials").get(material_name).identity()
        == block.materials[material_name]._definition_fields.identity()
    )
    original: np.ndarray = part.set_nodes["Fixed"].copy()
    part.set_nodes["Fixed"][0] = original[1]
    assert part._definition_fields.table("set_nodes", "Fixed")[0].item() == original[1]
    part.set_nodes["Fixed"] = original

    design: torch.Tensor = torch.tensor(0.025, requires_grad=True)
    assembly._kernel.registry("load").get("p").set(
        "_parameter_storage", (2 * design).reshape(1)
    )
    assert assembly.get_object("p") is pressure
    torch.testing.assert_close(pressure.parameters, 2 * design)
    result: BaseResult = model.solve(tolerance=1e-10)
    assert result.converged
    gradient: torch.Tensor = torch.autograd.grad(result.GC.square().sum(), design)[0]
    assert torch.isfinite(gradient) and gradient.abs() > 0
    snapshot: Assembly = Assembly(result._model)
    frozen: torch.Tensor = snapshot.get_load("p").parameters.clone()
    with torch.no_grad():
        pressure.parameters.fill_(0.09)
    torch.testing.assert_close(assembly._kernel.variables()[1], torch.tensor([0.09]))
    torch.testing.assert_close(snapshot.get_load("p").parameters, frozen)
    assembly.delete_load("p")
    assert not assembly._kernel.registry("load").contains("p")


def test_part_properties_share_native_state_across_import_and_restore(
    tmp_path: Path,
) -> None:
    """Check both directions of editing an imported, compiled and restored part.

    Args:
        tmp_path: Destination for a native-only archive.
    """
    import os

    from torchfea.model.part import Part

    model: FEAController = fe.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    assembly: Assembly = model.assembly
    part: Part = assembly.get_part("Tet")
    assert type(part) is Part and assembly.get_instance("Tet").part is part
    native = assembly._kernel.registry("part").get("Tet")
    scale = torch.tensor(1.2, requires_grad=True)
    native.set("nodes", part.nodes * scale)
    torch.testing.assert_close(
        torch.autograd.grad(part.nodes.sum(), scale)[0], torch.tensor(3.0)
    )
    native.set_midpoint((1, 2), 7)
    assert part.mid_pt_idxmap[1, 2] == 7
    part.mid_pt_idxmap[2, 1] = 7
    assert native.midpoint((2, 1)) == 7

    surface = native.get("surfaces")
    labels: torch.Tensor = part.elems["C3D4"]._elems_index
    surface.set_face("extra", [(labels, 0)])
    face = part.surfaces["extra"]
    assert face[0][1] == 0 and face[0][0][0] == labels.item()
    face[0] = (labels.numpy(), 1)
    assert surface.faces("extra")[0][1] == 1
    compiled = native.named_surface("extra")
    torch.testing.assert_close(compiled[0], part.extract_surfaces("extra")[0]._elems)

    assembly.initialize()
    torch.testing.assert_close(part.surfaces.get_trimesh("extra"), compiled[0])
    assert part.surfaces.get_elements("extra")[0].gaussian_weight.numel() > 0
    saved: Path = tmp_path / "native-only.npz"
    snapshot = assembly._snapshot()
    _native.check(_native.lib.torchfea_model_save(snapshot.ptr, os.fsencode(saved)))
    restored: Part = fe.load_model(saved).assembly.get_part("Tet")
    assert type(restored) is Part
    torch.testing.assert_close(restored.nodes, part.nodes)
    torch.testing.assert_close(
        restored.extract_surfaces("extra")[0]._elems, compiled[0]
    )


def test_constraint_forwards_native_state_and_mutates_original_list() -> None:
    """Check the same list, field identity and rotation gradient through the public couple API."""
    model: FEAController = fe.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    assembly: Assembly = model.assembly
    reference: str = assembly.add_reference_point(
        fe.ReferencePoint([0.0, 0.0, 0.0]), "head"
    )
    couple = fe.constraints.Couple("Tet", "Fixed", reference)
    assembly.add_constraint(couple, "joint")
    assembly.initialize()
    native = assembly._kernel.registry("constraint").get("joint")
    fields = assembly.get_RGC()
    rp: int = native.get("_rp_index")
    nodes: int = native.get("_couple_index")
    rotation = torch.tensor([0.03, -0.02, 0.01, 0.1, 0.2, -0.15], requires_grad=True)
    fields[rp] = rotation
    before = fields[nodes]
    offsets = native.get("_ref_location")
    expected = before.index_put(
        (native.get("_indexNodes"),),
        rotation[:3] + Rotation.from_rotvec(rotation[3:]).apply(offsets) - offsets,
    )
    assert couple.modify_RGC(fields) is fields
    assert fields[rp] is rotation
    torch.testing.assert_close(fields[nodes], expected)
    torch.testing.assert_close(
        torch.autograd.grad(fields[nodes].square().sum(), rotation, retain_graph=True)[
            0
        ],
        torch.autograd.grad(expected.square().sum(), rotation)[0],
    )
    assert set(vars(couple)) <= {"_binding_handle", "_fields_handle"}
    masks = [np.ones(field.shape, dtype=bool) for field in fields]
    masks[rp][:] = False
    assert couple.set_required_DoFs(masks) is masks
    assert not masks[nodes][couple._indexNodes].any()
    assert masks[rp].all()


def test_couple_tangent_through_public_displacement() -> None:
    """Compare the reduced force and tangent to derivatives of the public rigid motion."""
    model = fe.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    assembly = model.assembly
    assembly.add_reference_point(fe.ReferencePoint([0.0, 0.0, 0.0]), "head")
    couple = fe.constraints.Couple("Tet", "Fixed", "head")
    assembly.add_constraint(couple, "joint")
    assembly.initialize()
    # Use the full coordinates including the dependent DOFs. The public mask
    # selects the system retained by the analytic sparse reduction.
    sizes = [block.numel() for block in assembly.get_RGC()]
    shapes = [block.shape for block in assembly.get_RGC()]

    def fields(q: torch.Tensor) -> list[torch.Tensor]:
        """Recover the model's coordinate blocks from a flat input."""
        return [block.reshape(shape) for block, shape in zip(q.split(sizes), shapes)]

    def displacement(q: torch.Tensor) -> torch.Tensor:
        """Evaluate the public kinematic mapping in the original coordinate order."""
        return torch.cat([block.flatten() for block in couple.modify_RGC(fields(q))])

    q = torch.linspace(-0.2, 0.4, sum(sizes), dtype=torch.float64)
    values = displacement(q)
    generator = torch.Generator().manual_seed(137)
    residual = torch.randn(values.shape, generator=generator, dtype=q.dtype)
    # A nonsymmetric matrix checks both directions of the transformation.
    matrix = torch.randn((q.numel(), q.numel()), generator=generator, dtype=q.dtype)
    active = torch.ones_like(q, dtype=torch.bool)
    active[couple.get_output_dofs()] = False

    def projected_force(x: torch.Tensor) -> torch.Tensor:
        """Pull the linearized residual back through the public coordinate map."""
        mapped = displacement(x)
        force = residual + matrix @ (mapped - values)
        return torch.autograd.grad(mapped, x, force, create_graph=True)[0]

    independent = q.detach().requires_grad_()
    expected_force = projected_force(independent)
    expected_tangent = torch.autograd.functional.jacobian(projected_force, independent)
    rows = matrix.nonzero().T
    f, indices, data = couple.modify_R_K(fields(q), residual, rows, matrix[tuple(rows)])
    tangent = matrix.index_put(tuple(indices), data, accumulate=True)
    torch.testing.assert_close((residual + f)[active], expected_force[active])
    torch.testing.assert_close(
        tangent[active][:, active], expected_tangent[active][:, active]
    )


def test_named_accessors_preserve_graph_and_validate_child_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise model properties with the generic field and namespace entry points disabled.

    Args:
        monkeypatch: Temporarily disables extension-field access for this test.
    """

    def generic_access(*_args: object) -> None:
        """Fail when a fixed property tries to dispatch on a field name."""
        pytest.fail("Fixed properties must call the named C ABI")

    for method in ("get", "set", "children", "set_children", "table", "set_tables"):
        monkeypatch.setattr(_native.DefinitionFields, method, generic_access)

    block = fe.elements.C3D4(torch.tensor([1]), torch.tensor([[0, 1, 2, 3]]))
    nodes = torch.arange(12, dtype=torch.float64, requires_grad=True)
    part = fe.Part(nodes.reshape(4, 3))
    instance = fe.Instance("mesh")
    assert instance._RGC_index is None
    assert instance._index_start is None
    instance._RGC_requirements = (4, 3)
    assert instance._RGC_requirements == (4, 3)
    instance._RGC_requirements = [4]
    instance._RGC_requirements.append(3)
    assert list(instance._RGC_requirements) == [4, 3]
    instance._RGC_requirements = 6
    assert instance._RGC_requirements == 6
    instance.part = part
    with pytest.raises(ValueError, match="child definition"):
        _native.instance_set_part(instance._definition_fields, block._definition_fields)
    assert instance.part is part
    with pytest.raises(ValueError, match="definition class"):
        _native.instance_get_part(block._definition_fields)
    instance.part = None
    assert instance.part is None

    part.elems = {"solid": block}
    part.set_nodes = {"fixed": np.array([0, 3])}
    assembly = fe.Assembly()
    assembly.add_part(part, "mesh")
    assert assembly.get_parts()["mesh"] is part
    assert part.elems["solid"] is block
    np.testing.assert_array_equal(part.set_nodes["fixed"], [0, 3])
    torch.testing.assert_close(
        torch.autograd.grad(part.nodes.sum(), nodes)[0], torch.ones_like(nodes)
    )


def test_body_force_native_construction_and_element_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check native initialization, element identity and the body force design gradient."""

    def reject_python_initialization(*_arguments: object) -> None:
        """Fail if assembly preparation dispatches through a Python element or part."""
        pytest.fail("Assembly initialization must run in C++")

    monkeypatch.setattr(fe.Part, "initialize", reject_python_initialization)
    monkeypatch.setattr(fe.elements.C3D4, "initialize", reject_python_initialization)
    model = fe.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    load = fe.loads.BodyForce("Tet", "C3D4")
    expected = torch.tensor([0.0, 0.0, -9.81e-6], dtype=torch.float64)
    torch.testing.assert_close(load.parameters, expected, atol=0, rtol=0)
    model.assembly.add_load(load, "gravity")
    model.assembly.initialize()
    state = torch.zeros(12)
    expected_force = -expected.expand(4, 3).flatten() / 24
    torch.testing.assert_close(model.assembly.assemble_force(GC=state), expected_force)
    for hidden in ("_element", "_pdU_indices", "_pdU_values", "force_density"):
        with pytest.raises(AttributeError):
            setattr(load, hidden, None)

    design = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
    from_tensor = fe.loads.BodyForce("Tet", "C3D4", design)
    assert from_tensor.parameters.device.type == "cpu"
    assert from_tensor.parameters.dtype == torch.float64
    torch.testing.assert_close(
        torch.autograd.grad(from_tensor.parameters.sum(), design)[0],
        torch.ones_like(design),
    )

    load.parameters = design
    residual = model.assembly.assemble_force(GC=state).reshape(4, 3)
    torch.testing.assert_close(
        residual, -design.detach().to(state).expand_as(residual) / 24
    )
    weights = state.new_tensor([1.0, 2.0, 4.0])
    (gradient,) = torch.autograd.grad((residual * weights).sum(), design)
    torch.testing.assert_close(gradient, -weights.to(design) / 6)


def test_native_initialization_preserves_registered_state_on_error() -> None:
    """A failed constructor call on a registered handle leaves the prior definition intact."""
    load = fe.loads.Pressure("Tet", "Loaded", 0.05)
    assembly = fe.Assembly()
    assembly.add_load(load, "p")
    with pytest.raises((ValueError, RuntimeError)):
        _native.pressure_init(
            load._definition_fields, "different", "replacement", [1.0, 2.0]
        )
    registered = assembly.get_load("p")
    assert registered is load
    assert registered.parameters.item() == 0.05
    record, _ = registered._serialize()
    assert record["instance_name"][0] == "Tet"
    assert record["surface_set"][0] == "Loaded"
    assert list(fe.boundarys.Boundary_Condition("Tet", "Fixed", []).indexDoF) == []
    assert list(fe.boundarys.Boundary_Condition_RP("head").indexDoF) == list(range(6))


def test_indexed_penalty_assembles_nodal_and_rotational_dofs(tmp_path: Path) -> None:
    """Check the full RGC residual, COO tangent, load derivative and archive replay."""
    model = fe.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    assembly = model.assembly
    model.add_reference_point([0.2, 0.3, 0.4])
    reference_name = next(iter(assembly.get_reference_points()))
    target = torch.tensor(0.015, dtype=torch.float64, requires_grad=True)
    assembly.add_load(fe.loads.Penalty_DoF("Tet", 11, -0.04, 23.), "nodal")
    assembly.add_load(fe.loads.Penalty_DoF(reference_name, 4, target, 13., "rp"), "rotation")
    assembly.initialize()
    state = torch.linspace(-0.02, 0.03, 13, dtype=torch.float64, requires_grad=True)
    direction = torch.arange(state.numel(), dtype=state.dtype).cos()
    potential = assembly.get_potential_energy(GC=state)
    (gradient,) = torch.autograd.grad(potential, state, create_graph=True)
    residual = assembly.assemble_force(GC=state)
    torch.testing.assert_close(gradient, residual)
    torch.testing.assert_close(residual[-1], 13. * (state[-1] - target))
    (target_derivative,) = torch.autograd.grad(residual[-1], target)
    torch.testing.assert_close(target_derivative, target.new_tensor(-13.))

    assembled_residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    matrix = torch.sparse_coo_tensor(indices, values, (state.numel(), state.numel())).to_dense()
    (hessian_product,) = torch.autograd.grad(gradient.dot(direction), state)
    torch.testing.assert_close(assembled_residual, residual)
    torch.testing.assert_close(matrix @ direction, hessian_product)
    torch.testing.assert_close(matrix[-1, -1], state.new_tensor(13.))

    path = tmp_path / "penalty.npz"
    model.save_model(path)
    restored = fe.FEAController.load_model(path)
    assert isinstance(restored.assembly.get_load("rotation"), fe.loads.Penalty_DoF)
    torch.testing.assert_close(restored.assembly.assemble_force(GC=state), residual)


def test_springs_couple_reference_translations_in_coo(tmp_path: Path) -> None:
    """Check the spring residual, cross-reference tangent and archive replay."""
    model = fe.FEAController()
    assembly = model.assembly = fe.Assembly()
    model.solver = fe.solver.StaticImplicitSolver()
    assembly.add_reference_point(fe.ReferencePoint([0., 0., 0.]), "left")
    assembly.add_reference_point(fe.ReferencePoint([2., 0., 0.]), "right")
    assembly.add_load(fe.loads.Spring_RP_RP("left", "right", 10.), "between")
    assembly.add_load(fe.loads.Spring_RP_Point("right", [4., 0., 0.], 5.), "anchor")
    assembly.initialize()

    state = torch.tensor([0.0, 0., 0., 0.2, 0., 0.], dtype=torch.float64, requires_grad=True)
    energy = assembly.get_potential_energy(GC=state)
    (gradient,) = torch.autograd.grad(energy, state, create_graph=True)
    residual = assembly.assemble_force(GC=state)
    torch.testing.assert_close(residual, state.new_tensor([-2., 0., 0., 3., 0., 0.]))
    torch.testing.assert_close(gradient, residual)
    assembled_residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    matrix = torch.sparse_coo_tensor(indices, values, (6, 6)).to_dense()
    (left_column,) = torch.autograd.grad(gradient[0], state)
    torch.testing.assert_close(assembled_residual, residual)
    torch.testing.assert_close(matrix[:, 0], left_column)
    torch.testing.assert_close(matrix[0, 3], state.new_tensor(-10.))

    path = tmp_path / "springs.npz"
    model.save_model(path)
    restored = fe.FEAController.load_model(path)
    torch.testing.assert_close(restored.assembly.assemble_force(GC=state), residual)

    point = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    assembly.get_reference_point("right").node = point
    assembly.get_load("between").rest_length = 2.0
    force = assembly.assemble_force(GC=state)
    (point_gradient,) = torch.autograd.grad(force[0], point)
    torch.testing.assert_close(point_gradient, point.new_tensor([-10.0, 0.0, 0.0]))
