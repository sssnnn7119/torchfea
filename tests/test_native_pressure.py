from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
import torchfea
from torchfea.model.assembly import Assembly
from torchfea.model_hash import controller_hashes
from torchfea.solver.static.result import StaticResult

if TYPE_CHECKING:
    from logging import Logger

    from torchfea.controller import FEAController
    from torchfea.inp import FEA_INP
    from torchfea.model.boundarys.boundary_condition import Boundary_Condition
    from torchfea.model.loads.pressure import Pressure
    from torchfea.solver.baseresult import BaseResult


def test_equilibrium_pressure_gradient_and_archive(tmp_path: Path) -> None:
    """
    Checks archive replay, fixed nodes and the adjoint against finite differences.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    model: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.06, "p")
    path: Path = tmp_path / "model.npz"
    model.save_model(path)
    loaded: FEAController = torchfea.FEAController.load_model(path)
    reference: Any = model.solve(tolerance=1e-12).displacement
    pressure: torch.Tensor = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    loaded.assembly.get_load("p").parameters = pressure
    displacement: Any = loaded.solve(tolerance=1e-12).displacement
    torch.testing.assert_close(displacement, reference)
    assert torch.count_nonzero(displacement[:3]) == 0
    assert displacement[3, 2] < 0

    # The adjoint belongs to the forward call and survives model destruction.
    def solve(
        archive: FEAController, pressure_override: float | torch.Tensor
    ) -> torch.Tensor:
        """
        Returns the displacements used in the finite-difference check.

        Args:
            archive: Model restored from the saved archive.
            pressure_override: Pressure value for the perturbed equilibrium solve.

        Returns:
            Displacements used by the finite-difference check.
        """
        archive.assembly.get_load("p").parameters = pressure_override
        return archive.solve(tolerance=1e-12).displacement

    # The reference Armijo search leaves roundoff-sized residuals; resolve the finite difference above that noise.
    assert torch.autograd.gradcheck(solve, (loaded, pressure), eps=1e-4, atol=1e-8, rtol=1e-5)
    del loaded
    displacement[3, 2].backward()
    assert pressure.grad < 0


def test_coupled_face_rotation_and_two_pressure_gradients(tmp_path: Path) -> None:
    """
    Checks finite rigid motion and independent pressure VJPs on a six-tetrahedron cube.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    fixture: Path = tmp_path / "cube.inp"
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
    model: FEAController = torchfea.FEAController.from_inp(fixture)
    model.fix_nodes("Cube", "Bottom")
    reference_point: int = model.add_reference_point([0.5, 0.5, 1.0])
    model.couple("Cube", "Head", reference_point)
    model.add_pressure("Cube", "Left", 0.08, "left")
    model.add_pressure("Cube", "Right", 0.02, "right")
    pressures: torch.Tensor = torch.tensor(
        [0.08, 0.02], dtype=torch.float64, requires_grad=True
    )
    top: torch.Tensor = pressures.new_tensor(
        [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )

    def solve(overrides: torch.Tensor) -> torch.Tensor:
        """
        Returns coupled face displacements for two independent pressure inputs.

        Args:
            overrides: Load values for the perturbed equilibrium.

        Returns:
            Displacements used by the finite-difference check.
        """
        for name, value in zip(("left", "right"), overrides):
            model.assembly.get_load(name).parameters = value
        return model.solve(tolerance=1e-11).displacement[4:]

    displacement: torch.Tensor = solve(pressures)
    assert displacement[:, 2].max() - displacement[:, 2].min() > 1e-3
    torch.testing.assert_close(torch.pdist(top + displacement), torch.pdist(top))
    assert torch.autograd.gradcheck(solve, (pressures,), atol=1e-7, rtol=1e-4)

    reference: torch.Tensor = model.assembly.get_part("Cube").nodes
    direction: torch.Tensor = torch.zeros_like(reference)
    direction[6, 0] = 1.0
    shape: torch.Tensor = reference.new_zeros(())

    def move_corner(assembly: Assembly, parameter: float | torch.Tensor) -> None:
        """
        Moves one coupled node relative to the reference point.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            parameter: Coefficient supplied to the model or native kernel.
        """
        assembly.get_part("Cube").nodes = reference + parameter * direction

    def corner_objective(result: StaticResult, assembly: Assembly) -> torch.Tensor:
        """
        Uses both finite-rotation kinematics and the reduced state.

        Args:
            result: Saved equilibrium state.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Corner objective.
        """
        return result.displacement[6, 2] + result.GC[-2]

    base: BaseResult = model.solve(tolerance=1e-11)
    derivative: Any = model.solver.get_sensitivity(
        base, shape, move_corner, corner_objective
    )
    with torch.no_grad():
        samples: list[Any] = []
        for delta in (-1e-6, 1e-6):
            move_corner(model.assembly, shape + delta)
            samples.append(
                corner_objective(model.solve(tolerance=1e-11), model.assembly)
            )
    torch.testing.assert_close(
        derivative, (samples[1] - samples[0]) / 2e-6, atol=1e-7, rtol=1e-4
    )


def test_class_bindings_and_pressure_sensitivity(tmp_path: Path) -> None:
    """
    Checks old-style model ownership, reduced and nodal adjoints, and native archives.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    import zipfile

    inp: FEA_INP = torchfea.FEA_INP()
    inp.read_inp(Path(__file__).with_name("pressure_tetra.inp"))
    fe: FEAController = torchfea.from_inp(inp)
    independent: FEAController = torchfea.from_inp(inp)
    fe.solver = torchfea.solver.StaticImplicitSolver(tol_error=1e-12)
    load: Pressure = torchfea.loads.Pressure("Tet", "Loaded", 0.06)
    fe.assembly.add_load(load, "load")
    boundary: Boundary_Condition = torchfea.boundarys.Boundary_Condition("Tet", "Fixed")
    assert fe.assembly.add_boundary(boundary, "fixed") == "fixed"
    assert fe.assembly.get_boundary("fixed") == boundary
    assert (
        independent.assembly.add_load(
            torchfea.loads.Pressure("Tet", "Loaded", 0.03), "load"
        )
        == "load"
    )
    assert fe.assembly.get_instance("Tet").part is fe.assembly.get_part("Tet")

    design: torch.Tensor = torch.tensor(0.03, dtype=torch.float64, requires_grad=True)

    def apply_pressure(assembly: Assembly, design_vars: torch.Tensor) -> None:
        """
        Maps the scalar design variable to twice its value in pressure units.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            design_vars: Design tensor with respect to which the objective is
                differentiated.
        """
        assembly.get_load("load").parameters = 2 * design_vars

    def objective(result: StaticResult, assembly: Assembly) -> torch.Tensor:
        """
        Seeds both equilibrium outputs and includes a direct pressure term.

        Args:
            result: Saved equilibrium state.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Objective.
        """
        return (
            result.displacement.square().mean()
            + result.GC[-1]
            + assembly.get_load("load").parameters
        )

    apply_pressure(fe.assembly, design)
    result: BaseResult = fe.solve(tolerance=1e-12)
    assert isinstance(result, torchfea.solver.StaticResult) and result.converged
    assert result.GC.shape == (3,) and result.displacement.shape == (4, 3)
    automatic: torch.Tensor = torch.autograd.grad(
        objective(result, fe.assembly), design
    )[0]
    explicit: torch.Tensor = fe.solver.get_sensitivity(
        result, design, apply_pressure, objective
    )
    torch.testing.assert_close(automatic, explicit)
    with torch.no_grad():
        values: list[Any] = []
        for step in [-1e-4, 1e-4]:
            apply_pressure(fe.assembly, design + step)
            values.append(objective(fe.solve(tolerance=1e-12), fe.assembly))
        torch.testing.assert_close(
            explicit, (values[1] - values[0]) / 2e-4, atol=1e-8, rtol=1e-5
        )
    load.parameters = 0.08
    torch.testing.assert_close(
        fe.solver.get_sensitivity(result, design, apply_pressure, objective), explicit
    )
    assert load.parameters.item() == 0.08
    archive: Path = tmp_path / "model.npz"
    fe.save_model(archive, if_save_source_code=False)
    with zipfile.ZipFile(archive) as saved:
        assert "source_code.npy" not in saved.namelist()
    restored: FEAController = torchfea.load_model(archive)
    assert restored.solver.tol_error == 1e-12
    assert restored.assembly.get_load("load").parameters.item() == 0.08
    assert restored.assembly.get_boundary("fixed") == boundary
    result.save(tmp_path / "result.npz")
    saved: zipfile.ZipFile | StaticResult = torchfea.solver.StaticResult.load(
        tmp_path / "result.npz"
    )
    torch.testing.assert_close(saved.GC, result.GC)
    torch.testing.assert_close(saved.displacement, result.displacement)
    assert saved.total_time == result.total_time


def test_geometry_and_load_share_one_adjoint(tmp_path: Path) -> None:
    """
    Checks simultaneous shape and load design, including an archived no-grad equilibrium.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    fe: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.06, "p")
    initial: torch.Tensor = fe.assembly.get_part("Tet").nodes
    design: torch.Tensor = initial.new_tensor([1.04, 0.075], requires_grad=True)

    def apply(assembly: Assembly, values: torch.Tensor) -> None:
        """
        Scales the mesh height and prescribes an independent surface traction.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            values: Values in the order required by the receiving object.
        """
        scale: torch.Tensor = torch.stack(
            (values.new_ones(()), values.new_ones(()), values[0])
        )
        assembly.get_part("Tet").nodes = initial * scale
        assembly.get_load("p").parameters = values[1]

    def objective(result: StaticResult, assembly: Assembly) -> torch.Tensor:
        """
        Combines a displacement objective with an explicit geometry term.

        Args:
            result: Saved equilibrium state.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Objective.
        """
        return (
            result.GC[-1]
            + result.displacement.square().mean()
            + 0.01 * assembly.get_part("Tet").nodes[3, 2]
        )

    apply(fe.assembly, design)
    live: BaseResult = fe.solve(tolerance=1e-12)
    automatic: torch.Tensor
    (automatic,) = torch.autograd.grad(objective(live, fe.assembly), design)
    with torch.no_grad():
        result: BaseResult = fe.solve(tolerance=1e-12)
        fe.save_model(tmp_path / "shape.npz")
        result.save(tmp_path / "solution.npz")

    explicit: Any = fe.solver.get_sensitivity(result, design, apply, objective)
    torch.testing.assert_close(explicit, automatic)
    restored: FEAController = torchfea.load_model(tmp_path / "shape.npz")
    archived: StaticResult = torchfea.solver.StaticResult.load(
        tmp_path / "solution.npz"
    )
    restored.assembly.get_load("p").parameters = 0.01
    torch.testing.assert_close(
        restored.solver.get_sensitivity(archived, design, apply, objective), explicit
    )
    with torch.no_grad():
        differences: list[Any] = []
        for perturbation in torch.eye(2, dtype=torch.float64) * 1e-6:
            values: list[Any] = []
            for sign in (-1, 1):
                apply(fe.assembly, design + sign * perturbation)
                values.append(objective(fe.solve(tolerance=1e-12), fe.assembly))
            differences.append((values[1] - values[0]) / 2e-6)
    torch.testing.assert_close(explicit, torch.stack(differences), atol=1e-8, rtol=1e-5)


def test_native_adjoint_with_python_objective() -> None:
    """Traverses a user-defined Python autograd node from the C++ adjoint."""

    class Cubic(torch.autograd.Function):
        """Supply an objective with a custom autograd backward rule."""

        @staticmethod
        def forward(ctx: Any, value: Any) -> torch.Tensor:
            """
            Evaluate the custom differentiable objective.

            Args:
                ctx: PyTorch autograd context used to retain the forward inputs.
                value: Value to store or convert.

            Returns:
                Custom differentiable objective.
            """
            ctx.save_for_backward(value)
            return value.pow(3)

        @staticmethod
        def backward(ctx: Any, seed: torch.Tensor) -> torch.Tensor:
            """
            Propagate the upstream objective derivative.

            Args:
                ctx: PyTorch autograd context used to retain the forward inputs.
                seed: Upstream derivative supplied by autograd.

            Returns:
                Backward.
            """
            value: Any
            (value,) = ctx.saved_tensors
            return seed * 3 * value.square()

    fe: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.06, "p")
    design: torch.Tensor = torch.tensor(
        [[0.06, 0.50]], dtype=torch.float32, requires_grad=True
    )

    def apply(assembly: Assembly, values: torch.Tensor) -> None:
        """
        Apply.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            values: Values in the order required by the receiving object.
        """
        assembly.get_load("p").parameters = values[0, 0]

    def objective(result: StaticResult, assembly: Assembly) -> torch.Tensor:
        """
        Objective.

        Args:
            result: Saved equilibrium state.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Objective.
        """
        return (
            Cubic.apply(1 + result.GC[-1]) + assembly.get_load("p").parameters.square()
        )

    apply(fe.assembly, design)
    result: BaseResult = fe.solve(tolerance=1e-12)
    explicit: Any = fe.solver.get_sensitivity(result, design, apply, objective)
    expected: torch.Tensor
    (expected,) = torch.autograd.grad(objective(result, fe.assembly), design)
    torch.testing.assert_close(explicit, expected)
    assert explicit[0, 0] != 0 and explicit[0, 1] == 0


def test_native_logging_from_python(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """
    Checks native solver events, sink filtering, append, and logger reconfiguration.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        capfd: Captured output from the native file descriptors.
    """
    import logging
    import re

    import pytest

    fe: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.06, "p")
    path: Path = tmp_path / "求解.log"
    pressure: torch.Tensor = torch.tensor(
        [0.06], dtype=torch.float64, requires_grad=True
    )
    try:
        logger: Logger = torchfea.enable_logging(logging.INFO, path, logging.DEBUG)
        logger.info("来自 Python")
        fe.assembly.get_load("p").parameters = pressure
        fe.solve(tolerance=1e-12).GC.sum().backward()
        captured: Any = capfd.readouterr()
        records: str = path.read_text(encoding="utf-8")
        info: list[str] = [line.split(" | ")[-1] for line in captured.err.splitlines()]
        banner: str = "-" * 24
        assert info[:2] == ["来自 Python", f"{banner} FEA Start {banner}"]
        assert re.fullmatch(r"total_iter:\d+, total_time:\d+\.\d{2}", info[2])
        assert re.fullmatch(r"max_error:\d\.\d{4}e[+-]\d+", info[3])
        assert info[4:] == [f"{banner} FEA Finished {banner}"]
        file_info: list[str] = [
            line.split(" | ")[-1]
            for line in records.splitlines()
            if " | INFO    | " in line
        ]
        assert file_info == info

        titles: list[str] = [
            "iter",
            "alpha",
            "total",
            "energy",
            "delta_energy",
            "error",
            "Ktime",
            "linear",
            "search",
            "step",
        ]
        widths: tuple[int, int, int, int, int, int, int, int, int, int] = (
            8,
            8,
            8,
            15,
            15,
            15,
            10,
            10,
            10,
            10,
        )
        header: str = "".join(
            f"{title:^{width}}" for title, width in zip(titles, widths)
        )
        debug: list[str] = [
            line.split(" | ")[-1]
            for line in records.splitlines()
            if " | DEBUG   | torchfea.solver.static.solver | " in line
        ]
        rows: list[str] = captured.out.splitlines()
        assert len(rows) == 2 * len(debug) and len(debug) >= 2
        for index, message in enumerate(debug):
            assert rows[2 * index] == ("\x1b[1A\x1b[1A\x1b[K" if index else "") + header
            fields: list[list[str]] = [pair.split(":") for pair in message.split(", ")]
            assert [key for key, _ in fields] == [
                *titles[:2],
                "total_time",
                *titles[3:],
            ]
            values: list[str] = [value for _, value in fields]
            assert values[0] == str(index + 1)
            for value in values[1:3] + values[6:]:
                assert re.fullmatch(r"\d+\.\d{2}", value)
            for value in values[3:6]:
                assert re.fullmatch(r"-?\d\.\d{4}e[+-]\d+", value)
            assert rows[2 * index + 1] == "".join(
                f"{v:^{w}}" for v, w in zip(values, widths)
            )

        torchfea.enable_logging(logging.ERROR, path, logging.WARNING)
        logger.warning("file only")
        with pytest.raises(RuntimeError):
            torchfea.enable_logging(log_file=tmp_path / "missing" / "solver.log")
        with pytest.raises(RuntimeError):
            fe.solve(tolerance=-1)
        console: str = capfd.readouterr().err
        updated: str = path.read_text(encoding="utf-8")
        assert updated.startswith(records)
        assert "file only" not in console and updated.count("file only") == 1
        assert console == ""
        assert len(updated[len(records) :].splitlines()) == 1

        fe.solver.maximum_iteration = fe.solver.maximum_cutbacks = 1
        assert not fe.solve().converged
        final_log: str = path.read_text(encoding="utf-8")
        assert [
            line.split(" | ")[-1] for line in final_log[len(updated) :].splitlines()
        ] == [
            "maximum iteration reached",
            "static solve stopped at load factor 0 after 1 cutbacks",
        ]
        updated = final_log
        capfd.readouterr()
    finally:
        torchfea.disable_logging()

    fe.solve()
    captured = capfd.readouterr()
    assert captured.err == ""
    assert captured.out.splitlines()[0] == header
    assert path.read_text(encoding="utf-8") == updated


def test_cuda_equilibrium_and_pressure_adjoint(tmp_path: Path) -> None:
    """
    Checks CPU inputs, results, callbacks and gradients with CUDA and CPU compute backends.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cpu: torch.device = torch.device("cpu")

    def solve(device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Solve.

        Args:
            device: Device on which the native kernels execute.

        Returns:
            Displacements used by the finite-difference check.
        """
        model: FEAController = torchfea.FEAController.from_inp(
            Path(__file__).with_name("pressure_tetra.inp")
        )
        model.fix_nodes("Tet", "Fixed")
        pressure: torch.Tensor = torch.tensor(
            0.12, dtype=torch.float64, device=cpu, requires_grad=True
        )
        model.add_pressure("Tet", "Loaded", pressure, "p")
        model.solver = torchfea.solver.StaticImplicitSolver(device=device)
        result: BaseResult = model.solve(tolerance=1e-12, need_jacobian=True)
        assert result.converged
        assert all(
            field.device == cpu
            for field in (
                model.assembly.get_load("p").parameters,
                result.work_conditions.load_info["p"],
                result.GC,
                result.displacement,
                result.jacobian["p"],
                model.solver.get_total_energy(result.GC),
                *model.solver.get_stiffness_matrix(result.GC),
            )
        )
        result.displacement.square().mean().backward()
        assert pressure.grad.device == cpu

        def apply(assembly: Assembly, design: torch.Tensor) -> None:
            """
            Apply.

            Args:
                assembly: Assembly providing the model geometry and registered
                    objects.
                design: Current values of the differentiable design variables.
            """
            assert design.device == cpu and design.requires_grad
            assembly.get_load("p").parameters = design

        def objective(state: StaticResult, assembly: Assembly) -> torch.Tensor:
            """
            Objective.

            Args:
                state: State.
                assembly: Assembly providing the model geometry and registered
                    objects.

            Returns:
                Objective.
            """
            assert state.displacement.device == state.GC.device == cpu
            return state.displacement.square().mean()

        adjoint: torch.Tensor = model.solver.get_sensitivity(
            result, pressure, apply, objective
        )
        assert adjoint.device == cpu
        torch.testing.assert_close(pressure.grad, adjoint, rtol=1e-8, atol=1e-12)
        if device == "cuda:0":
            # A device copy supplied by an existing caller must not become the callback variable.
            supplied: torch.Tensor = pressure.detach().to(device)
            torch.testing.assert_close(
                model.solver.get_sensitivity(result, supplied, apply, objective),
                adjoint,
            )
            path: Path = tmp_path / "cuda-equilibrium.npz"
            result.save(path)
            restored: StaticResult = torchfea.solver.StaticResult.load(path)
            assert (
                restored.GC.device
                == restored.displacement.device
                == restored.work_conditions.load_info["p"].device
                == cpu
            )

            def jacobian_objective(
                state: StaticResult, assembly: Assembly
            ) -> torch.Tensor:
                """
                Jacobian objective.

                Args:
                    state: State.
                    assembly: Assembly providing the model geometry and registered
                        objects.

                Returns:
                    Jacobian objective.
                """
                return state.GC.sum() + state.jacobian["p"].sum()

            jacobian_adjoint: torch.Tensor = model.solver.get_jacobian_sensitivity(
                result, supplied, ["p"], apply, jacobian_objective
            )
            assert jacobian_adjoint.device == cpu and jacobian_adjoint.isfinite()
        return result.GC.detach(), pressure.grad

    with torch.device("cuda"):
        gpu_results: tuple[torch.Tensor, torch.Tensor] = solve("cuda:0")
        assert torch.empty(0).device.type == "cuda"
    for actual, reference in zip(gpu_results, solve("cpu")):
        torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-12)


def test_controller_and_input_document_are_independent() -> None:
    """Export the current mesh and loads into a document with independent records."""
    source = Path(__file__).with_name("pressure_tetra.inp").read_text()
    controller = torchfea.FEA_INP.from_text(source).to_controller()
    controller.assembly.add_load(
        torchfea.loads.Pressure("Tet", "Loaded", 0.25), "pressure"
    )
    document = torchfea.FEA_INP.from_controller(controller, nlgeom=False)
    assert "*DSLOAD" in document.to_text()
    assert len(document.steps) == 1
    assert len(document.steps[0].surface_loads) == 1
    assert document.to_controller().assembly.get_part("Global").nodes.shape == (4, 3)
    exported = document.to_text()
    controller.assembly.get_load("pressure").parameters = 0.5
    assert document.to_text() == exported
    assert torchfea.FEA_INP.from_controller(controller, nlgeom=False).to_text() != exported


def test_editable_input_and_hashes_follow_model_changes(tmp_path: Path) -> None:
    """Exercise lossless INP editing and native model identities through the public API.

    Args:
        tmp_path: Directory for the round-tripped input file.
    """
    source: bytes = (
        Path(__file__)
        .with_name("pressure_tetra.inp")
        .read_bytes()
        .replace(b"\n", b"\r\n")
    )
    unknown: bytes = b"*USER KEYWORD, extra=yes\r\n** raw \xff\r\n"
    document: FEA_INP = torchfea.FEA_INP.from_text(
        (source + unknown).decode("utf-8", "surrogateescape")
    )
    path: Path = tmp_path / "editable.inp"
    document.write_inp(path)
    assert path.read_bytes() == source + unknown
    document.part[0].node_blocks[0].coordinates[1, 0] = 2.0
    document.write_inp(path)
    assert path.read_bytes().endswith(unknown)
    assert b"20, 2, 0, 0" in path.read_bytes()
    model: FEAController = torchfea.from_inp(document)
    model.add_pressure("Tet", "Loaded", 0.06, "p")
    strict, compatible = controller_hashes(model)
    assert strict == model.model_hash == model.get_model_hash()
    assert compatible == model.get_result_compatibility_hash()
    model.assembly.get_load("p").parameters = 0.09
    updated_strict, updated_compatible = controller_hashes(model)
    assert updated_strict != strict
    assert updated_compatible == compatible
    document.part[0].node_blocks[0].coordinates[1, 0] = 3.0
    other: FEAController = torchfea.from_inp(document)
    other.add_pressure("Tet", "Loaded", 0.09, "p")
    assert other.get_result_compatibility_hash() != compatible
