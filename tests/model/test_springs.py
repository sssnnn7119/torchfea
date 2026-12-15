"""Native spring parameters survive solves, work-condition switches and serialization."""

from copy import deepcopy

import pytest
import torch
import torchfea
from torchfea.model.loads import Spring_RP_Point, Spring_RP_RP


@pytest.fixture(autouse=True)
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def spring_controller(kind, rest_length=None):
    controller = torchfea.FEAController()
    assembly = controller.assembly = torchfea.Assembly()
    assembly.add_reference_point(torchfea.ReferencePoint([0., 0., 0.]), "tip")
    if kind is Spring_RP_RP:
        assembly.add_reference_point(torchfea.ReferencePoint([2., 0., 0.]), "ground")
        assembly.add_boundary(
            torchfea.boundarys.Boundary_Condition_RP("ground", list(range(6))), "ground_fixed",
        )
        spring = kind("tip", "ground", 3., rest_length)
    else:
        spring = kind("tip", [2., 0., 0.], 3., rest_length)
    assembly.add_load(spring, "spring")
    assembly.add_load(torchfea.loads.Concentrate_Force("tip", [0.3, 0., 0.]), "force")
    assembly.add_boundary(
        torchfea.boundarys.Boundary_Condition_RP("tip", [1, 2, 3, 4, 5]), "guided",
    )
    controller.solver = torchfea.solver.StaticImplicitSolver(tol_error=1e-10)
    return controller, spring


@pytest.mark.parametrize("kind", [Spring_RP_Point, Spring_RP_RP])
@pytest.mark.parametrize("rest_length", [None, 2.])
def test_spring_solve_and_native_roundtrip(kind, rest_length, tmp_path):
    controller, spring = spring_controller(kind, rest_length)
    result = controller.solve()
    assert result.converged
    assert result.GC.tolist() == pytest.approx([0.1])
    assert spring.rest_length.item() == 2.
    assert result.model_hash == controller.get_model_hash()
    model_path, result_path = tmp_path / "model.npz", tmp_path / "result.npz"
    controller.save_model(str(model_path), if_save_source_code=False)
    result.save(str(result_path))
    restored = torchfea.load_model(str(model_path))
    saved_result = torchfea.solver.StaticResult.load(str(result_path))
    restored.assembly.set_work_conditions(saved_result.work_conditions)
    assert saved_result.model_hash == restored.get_model_hash()
    assert type(restored.assembly.get_load("spring")) is kind
    torch.testing.assert_close(saved_result.GC, result.GC)


@pytest.mark.parametrize("kind", [Spring_RP_Point, Spring_RP_RP])
def test_work_conditions_own_parameter_values(kind):
    controller, spring = spring_controller(kind, 2.)
    controller.initialize()
    first = controller.assembly.get_work_conditions()
    original = first.load_info["spring"].clone()
    spring.k = 6.
    spring.rest_length = 1.
    if kind is Spring_RP_Point:
        spring.point = [4., 1., 0.]
    torch.testing.assert_close(first.load_info["spring"], original)
    controller.assembly.set_work_conditions(first)
    assert spring.k.item() == 3.
    assert spring.rest_length.item() == 2.
    if kind is Spring_RP_Point:
        assert spring.point.tolist() == [2., 0., 0.]
    # Restoring a result must not let later load edits mutate that result's case.
    spring.k = 9.
    torch.testing.assert_close(first.load_info["spring"], original)


@pytest.mark.parametrize("kind", [Spring_RP_Point, Spring_RP_RP])
def test_sequential_solves_preserve_prior_case_and_parent_hash(kind):
    parent, _ = spring_controller(kind, 2.)
    parent.initialize()
    worker = deepcopy(parent)
    first = worker.solve(if_initialize=False)
    worker.assembly.get_load("spring").k = 6.
    second = worker.solve(if_initialize=False)
    assert first.GC.tolist() == pytest.approx([0.1])
    assert second.GC.tolist() == pytest.approx([0.05])
    assert first.work_conditions.load_info["spring"][0].item() == 3.
    assert second.work_conditions.load_info["spring"][0].item() == 6.
    parent.assembly.set_work_conditions(first.work_conditions)
    assert parent.get_model_hash() == first.model_hash
    parent.assembly.set_work_conditions(second.work_conditions)
    assert parent.get_model_hash() == second.model_hash


def test_ground_spring_load_jacobian_uses_all_five_native_parameters():
    controller, _ = spring_controller(Spring_RP_Point, 2.)
    result = controller.solve()
    jacobian = controller.solver.get_jacobian(result, ["spring"])["spring"]
    # u = Px - L0 + force/k for this guided, collinear spring.
    expected = torch.tensor([[-0.3 / 3.**2, -1., 1., 0., 0.]])
    torch.testing.assert_close(jacobian, expected, atol=1e-10, rtol=1e-10)
