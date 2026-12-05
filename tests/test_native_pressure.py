from pathlib import Path

import torch
import torchfea


def test_equilibrium_pressure_gradient_and_archive(tmp_path):
    """Checks archive replay, fixed nodes and the adjoint against finite differences."""
    model = torchfea.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.06)
    path = tmp_path / "model.npz"
    model.save_model(path)
    loaded = torchfea.FEAController.load_model(path)
    reference = model.solve(tolerance=1e-12)
    pressure = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    displacement = loaded.solve(pressure, tolerance=1e-12)
    torch.testing.assert_close(displacement, reference)
    assert torch.count_nonzero(displacement[:3]) == 0
    assert displacement[3, 2] < 0
    # The adjoint belongs to the forward call and survives model destruction.
    def solve(pressure_override):
        """Returns the displacements used in the finite-difference check."""
        return loaded.solve(pressure_override, tolerance=1e-12)
    assert torch.autograd.gradcheck(solve, (pressure,), atol=1e-8, rtol=1e-5)
    del loaded
    displacement[3, 2].backward()
    assert pressure.grad < 0


def test_coupled_face_rotation_and_two_pressure_gradients(tmp_path):
    """Checks finite rigid motion and independent pressure VJPs on a six-tetrahedron cube."""
    fixture = tmp_path / "cube.inp"
    fixture.write_text("""*Part, name=Cube
*Node
1,0,0,0
2,1,0,0
3,1,1,0
4,0,1,0
5,0,0,1
6,1,0,1
7,1,1,1
8,0,1,1
*Element, type=C3D4, elset=Rubber
1,1,2,3,7
2,1,3,4,7
3,1,4,8,7
4,1,8,5,7
5,1,5,6,7
6,1,6,2,7
*Nset, nset=Bottom, generate
1,4,1
*Nset, nset=Head, generate
5,8,1
*Surface, name=Left
4,S3
*Surface, name=Right
5,S3
*Solid Section, elset=Rubber, material=Material
,
*End Part
*Material, name=Material
*Hyperelastic, neo hooke
0.225,0.444444
""")
    model = torchfea.FEAController.from_inp(fixture)
    model.fix_nodes("Cube", "Bottom")
    reference_point = model.add_reference_point([0.5, 0.5, 1.0])
    model.couple("Cube", "Head", reference_point)
    model.add_pressure("Cube", "Left", 0.08)
    model.add_pressure("Cube", "Right", 0.02)
    pressures = torch.tensor([0.08, 0.02], dtype=torch.float64, requires_grad=True)
    top = pressures.new_tensor([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])

    def solve(overrides):
        """Returns coupled face displacements for two independent pressure inputs."""
        return model.solve(overrides, tolerance=1e-11)[4:]

    displacement = solve(pressures)
    assert displacement[:, 2].max() - displacement[:, 2].min() > 1e-3
    torch.testing.assert_close(torch.pdist(top + displacement), torch.pdist(top))
    assert torch.autograd.gradcheck(solve, (pressures,), atol=1e-7, rtol=1e-4)
