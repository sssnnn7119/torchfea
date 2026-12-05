from pathlib import Path

import torch
import torchfea


def test_equilibrium_pressure_gradient_and_archive(tmp_path):
    """Checks archive replay, fixed nodes and the adjoint against finite differences."""
    model = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.06)
    path = tmp_path / "model.npz"
    model.save_model(path)
    loaded = torchfea.FEAController.load_model(path)
    reference = model.solve(tolerance=1e-12).displacement
    pressure = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    displacement = loaded.solve(pressure, tolerance=1e-12).displacement
    torch.testing.assert_close(displacement, reference)
    assert torch.count_nonzero(displacement[:3]) == 0
    assert displacement[3, 2] < 0

    # The adjoint belongs to the forward call and survives model destruction.
    def solve(pressure_override):
        """Returns the displacements used in the finite-difference check."""
        return loaded.solve(pressure_override, tolerance=1e-12).displacement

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
        return model.solve(overrides, tolerance=1e-11).displacement[4:]

    displacement = solve(pressures)
    assert displacement[:, 2].max() - displacement[:, 2].min() > 1e-3
    torch.testing.assert_close(torch.pdist(top + displacement), torch.pdist(top))
    assert torch.autograd.gradcheck(solve, (pressures,), atol=1e-7, rtol=1e-4)

    reference = model.assembly.get_part("Cube").nodes
    direction = torch.zeros_like(reference)
    direction[6, 0] = 1.0
    shape = reference.new_zeros(())

    def move_corner(assembly, parameter):
        """Moves one coupled node relative to the reference point."""
        assembly.get_part("Cube").nodes = reference + parameter * direction

    def corner_objective(result, assembly):
        """Uses both finite-rotation kinematics and the reduced state."""
        return result.displacement[6, 2] + result.GC[-2]

    base = model.solve(tolerance=1e-11)
    derivative = model.solver.get_sensitivity(
        base, shape, move_corner, corner_objective
    )
    with torch.no_grad():
        samples = []
        for delta in (-1e-6, 1e-6):
            move_corner(model.assembly, shape + delta)
            samples.append(
                corner_objective(model.solve(tolerance=1e-11), model.assembly)
            )
    torch.testing.assert_close(
        derivative, (samples[1] - samples[0]) / 2e-6, atol=1e-7, rtol=1e-4
    )


def test_class_bindings_and_pressure_sensitivity(tmp_path):
    """Checks old-style model ownership, reduced and nodal adjoints, and native archives."""
    import zipfile

    inp = torchfea.FEA_INP()
    inp.read_inp(Path(__file__).with_name("pressure_tetra.inp"))
    fe = torchfea.from_inp(inp)
    independent = torchfea.from_inp(inp)
    fe.solver = torchfea.solver.StaticImplicitSolver(tol_error=1e-12)
    load = torchfea.loads.Pressure("Tet", "Loaded", 0.06)
    fe.assembly.add_load(load, "load")
    boundary = torchfea.boundarys.Boundary_Condition("Tet", "Fixed")
    assert fe.assembly.add_boundary(boundary, "fixed") == "fixed"
    assert fe.assembly.get_boundary("fixed") == boundary
    assert (
        independent.assembly.add_load(
            torchfea.loads.Pressure("Tet", "Loaded", 0.03), "load"
        )
        == "load"
    )
    assert fe.assembly.get_instance("Tet").part is fe.assembly.get_part("Tet")

    design = torch.tensor(0.03, dtype=torch.float64, requires_grad=True)

    def apply_pressure(assembly, design_vars):
        """Maps the scalar design variable to twice its value in pressure units."""
        assembly.get_load("load").pressure = 2 * design_vars

    def objective(result, assembly):
        """Seeds both equilibrium outputs and includes a direct pressure term."""
        return (
            result.displacement.square().mean()
            + result.GC[-1]
            + assembly.get_load("load").pressure
        )

    apply_pressure(fe.assembly, design)
    result = fe.solve()
    assert isinstance(result, torchfea.solver.StaticResult) and result.converged
    assert result.GC.shape == (3,) and result.displacement.shape == (4, 3)
    automatic = torch.autograd.grad(objective(result, fe.assembly), design)[0]
    explicit = fe.solver.get_sensitivity(result, design, apply_pressure, objective)
    torch.testing.assert_close(automatic, explicit)
    with torch.no_grad():
        values = []
        for step in [-1e-6, 1e-6]:
            apply_pressure(fe.assembly, design + step)
            values.append(objective(fe.solve(), fe.assembly))
        torch.testing.assert_close(
            explicit, (values[1] - values[0]) / 2e-6, atol=1e-8, rtol=1e-5
        )
    load.pressure = 0.08
    torch.testing.assert_close(
        fe.solver.get_sensitivity(result, design, apply_pressure, objective), explicit
    )
    assert load.pressure.item() == 0.08
    archive = tmp_path / "model.npz"
    fe.save_model(archive, if_save_source_code=False)
    with zipfile.ZipFile(archive) as saved:
        assert "source_code.npy" not in saved.namelist()
    restored = torchfea.load_model(archive)
    assert restored.solver.tol_error == 1e-12
    assert restored.assembly.get_load("load").pressure.item() == 0.08
    assert restored.assembly.get_boundary("fixed") == boundary
    result.save(tmp_path / "result.npz")
    saved = torchfea.solver.StaticResult.load(tmp_path / "result.npz")
    torch.testing.assert_close(saved.GC, result.GC)
    torch.testing.assert_close(saved.displacement, result.displacement)
    assert saved.total_time == result.total_time


def test_geometry_and_load_share_one_adjoint(tmp_path):
    """Checks simultaneous shape and load design, including an archived no-grad equilibrium."""
    fe = torchfea.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.06, "p")
    initial = fe.assembly.get_part("Tet").nodes
    design = initial.new_tensor([1.04, 0.075], requires_grad=True)

    def apply(assembly, values):
        """Scales the mesh height and prescribes an independent surface traction."""
        scale = torch.stack((values.new_ones(()), values.new_ones(()), values[0]))
        assembly.get_part("Tet").nodes = initial * scale
        assembly.get_load("p").pressure = values[1]

    def objective(result, assembly):
        """Combines a displacement objective with an explicit geometry term."""
        return (
            result.GC[-1]
            + result.displacement.square().mean()
            + 0.01 * assembly.get_part("Tet").nodes[3, 2]
        )

    apply(fe.assembly, design)
    live = fe.solve(tolerance=1e-12)
    (automatic,) = torch.autograd.grad(objective(live, fe.assembly), design)
    with torch.no_grad():
        result = fe.solve(tolerance=1e-12)
        fe.save_model(tmp_path / "shape.npz")
        result.save(tmp_path / "solution.npz")

    explicit = fe.solver.get_sensitivity(result, design, apply, objective)
    torch.testing.assert_close(explicit, automatic)
    restored = torchfea.load_model(tmp_path / "shape.npz")
    archived = torchfea.solver.StaticResult.load(tmp_path / "solution.npz")
    restored.assembly.get_load("p").pressure = 0.01
    torch.testing.assert_close(
        restored.solver.get_sensitivity(archived, design, apply, objective), explicit
    )
    with torch.no_grad():
        differences = []
        for perturbation in torch.eye(2, dtype=torch.float64) * 1e-6:
            values = []
            for sign in (-1, 1):
                apply(fe.assembly, design + sign * perturbation)
                values.append(objective(fe.solve(tolerance=1e-12), fe.assembly))
            differences.append((values[1] - values[0]) / 2e-6)
    torch.testing.assert_close(explicit, torch.stack(differences), atol=1e-8, rtol=1e-5)


def test_native_adjoint_with_python_objective():
    """Traverses a user-defined Python autograd node from the C++ adjoint."""

    class Cubic(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value.pow(3)

        @staticmethod
        def backward(ctx, seed):
            (value,) = ctx.saved_tensors
            return seed * 3 * value.square()

    fe = torchfea.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.06, "p")
    design = torch.tensor([[0.06, 0.50]], dtype=torch.float32, requires_grad=True)

    def apply(assembly, values):
        assembly.get_load("p").pressure = values[0, 0]

    def objective(result, assembly):
        return Cubic.apply(1 + result.GC[-1]) + assembly.get_load("p").pressure.square()

    apply(fe.assembly, design)
    result = fe.solve(tolerance=1e-12)
    explicit = fe.solver.get_sensitivity(result, design, apply, objective)
    (expected,) = torch.autograd.grad(objective(result, fe.assembly), design)
    torch.testing.assert_close(explicit, expected)
    assert explicit[0, 0] != 0 and explicit[0, 1] == 0
