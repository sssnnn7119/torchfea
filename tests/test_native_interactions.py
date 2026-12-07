"""Check the migrated contact and joint models through native assembly."""

from pathlib import Path

import pytest
import torch
import torchfea as fe


def check_energy_derivatives(assembly: fe.Assembly, state: torch.Tensor) -> None:
    """Compares the assembled residual and tangent with derivatives of the total potential."""
    energy = assembly.get_potential_energy(GC=state)
    (gradient,) = torch.autograd.grad(energy, state, create_graph=True)
    force = assembly.assemble_force(GC=state)
    residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=state)
    tangent = torch.sparse_coo_tensor(indices, values, (state.numel(), state.numel()), check_invariants=True)
    direction = torch.cos(torch.arange(state.numel(), dtype=state.dtype))
    (action,) = torch.autograd.grad(gradient.dot(direction), state)
    torch.testing.assert_close(force, gradient, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(residual, gradient, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(tangent @ direction, action, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("joint_type", [fe.loads.SphericalJoint, fe.loads.SingleDoFJoint])
def test_joint_derivatives_and_archive(joint_type: type[fe.loads.BaseLoad], tmp_path: Path) -> None:
    """Checks both joint types at finite rotation and restores them from an archive."""
    controller = fe.FEAController()
    assembly = controller.assembly = fe.Assembly()
    controller.solver = fe.solver.StaticImplicitSolver()
    assembly.add_reference_point(fe.ReferencePoint([0.1, -0.3, 0.2]), "left")
    assembly.add_reference_point(fe.ReferencePoint([1.1, 0.2, -0.4]), "right")
    direction = (
        {"free_direction": [0.2, 0.3, -0.1, 0.2, 0.8, 1.1]}
        if joint_type is fe.loads.SingleDoFJoint else {}
    )
    joint = joint_type("left", "right", [0.4, 0.1, -0.1], k=4.5, **direction)
    assembly.add_load(joint, "joint")
    assembly.initialize()
    state = (torch.sin(torch.arange(12, dtype=torch.float64)) * 0.24).requires_grad_()
    check_energy_derivatives(assembly, state)

    path = tmp_path / "joint.npz"
    controller.save_model(path, if_save_source_code=False)
    restored = fe.load_model(path)
    assert type(restored.assembly.get_load("joint")) is joint_type
    torch.testing.assert_close(restored.assembly.assemble_force(GC=state), assembly.assemble_force(GC=state))


@pytest.mark.parametrize("self_contact", [False, True])
def test_contact_derivatives_and_archive(self_contact: bool, tmp_path: Path) -> None:
    """Checks active opposing faces and restores each contact type from an archive."""
    source = Path(__file__).with_name("pressure_tetra.inp").read_text()
    source = source.replace("5, S3", "5, S1")
    if self_contact:
        source = source.replace(
            "*Element,",
            "50, 0, 0.65, -0.32\n60, 1, 0.65, -0.32\n70, 0, -0.35, -0.32\n80, 0, 0.65, -1.32\n*Element,",
        )
        source = source.replace("5, 10, 20, 30, 40", "5, 10, 20, 30, 40\n6, 50, 60, 70, 80").replace(
            "5, S1", "5, S1\n6, S1"
        )
    controller = fe.from_inp(fe.FEA_INP.from_text(source), create_instance=False)
    assembly = controller.assembly
    first = fe.Instance("Tet")
    first.enabled = False
    assembly.add_instance(first, "first")
    if self_contact:
        contact = fe.loads.ContactSelf("first", "Loaded", penalty_factor_f=2.0, pair_batch_size=1)
    else:
        second = fe.Instance("Tet", [0., 0.65, -0.32], [torch.pi, 0., 0.])
        second.enabled = False
        assembly.add_instance(second, "second")
        contact = fe.loads.Contact("first", "second", "Loaded", "Loaded", penalty_factor_f=2.0, pair_batch_size=1)
    assembly.add_load(contact, "contact")
    assembly.initialize()
    state = (0.015 * torch.sin(torch.arange(assembly.get_GC().numel(), dtype=torch.float64))).requires_grad_()
    assert assembly.get_potential_energy(GC=state).item() > 1e-8
    check_energy_derivatives(assembly, state)

    # The checkpoint must retain geometry and parameter edges through mixed derivatives.
    penalty = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    geometry_scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    contact.penalty_factor_f = penalty
    part = assembly.get_part("Tet")
    part.nodes = part.nodes * geometry_scale
    direction = torch.cos(torch.arange(state.numel(), dtype=state.dtype))
    (gradient,) = torch.autograd.grad(assembly.get_potential_energy(GC=state), state, create_graph=True)
    design = (penalty, geometry_scale)
    mixed_energy = torch.autograd.grad(gradient.dot(direction), design, retain_graph=True)
    mixed_force = torch.autograd.grad(assembly.assemble_force(GC=state).dot(direction), design)
    assert all(component.abs().item() > 1e-10 for component in mixed_energy)
    torch.testing.assert_close(mixed_force, mixed_energy, atol=1e-10, rtol=1e-8)

    path = tmp_path / "contact.npz"
    controller.save_model(path, if_save_source_code=False)
    restored = fe.load_model(path)
    assert type(restored.assembly.get_load("contact")) is type(contact)
    torch.testing.assert_close(restored.assembly.assemble_force(GC=state), assembly.assemble_force(GC=state))
