from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
import torchfea
from torchfea.model.assembly import Assembly
from torchfea.solver.static.result import StaticResult

if TYPE_CHECKING:
    from torchfea.controller import FEAController
    from torchfea.model.assembly import WorkCondition
    from torchfea.model.elements.materials.base import Materials_Base
    from torchfea.model.elements.materials.hyperelastic import Yeoh
    from torchfea.model.loads.body_force import BodyForce
    from torchfea.model.part import Part
    from torchfea.solver.baseresult import BaseResult
    from torchfea.solver.sparse_solver import SparseSolver


@pytest.mark.parametrize(
    "cell_type", ["C3D4", "C3D6", "C3D8", "C3D10", "C3D15", "C3D20"]
)
def test_solid_and_surface_derivatives(cell_type: str) -> None:
    """
    Checks virtual work, COO tangent, consistent mass and surface differentiation.

    Args:
        cell_type: Abaqus element type used to select the integration kernel.
    """
    cls: Any = getattr(torchfea.elements, cell_type)
    coordinates: dict[str, list[list[int]]] = {
        "C3D4": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "C3D6": [[0, 0, -1], [1, 0, -1], [0, 1, -1], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
        "C3D8": [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
    }
    edges: dict[str, tuple[str, list[tuple[int, int]]]] = {
        "C3D10": ("C3D4", [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
        "C3D15": (
            "C3D6",
            [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
        ),
        "C3D20": (
            "C3D8",
            [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ],
        ),
    }
    if cell_type in edges:
        linear: str
        pairs: list[tuple[int, int]]
        linear, pairs = edges[cell_type]
        vertices: torch.Tensor = torch.tensor(coordinates[linear], dtype=torch.float64)
        nodes: torch.Tensor = torch.cat(
            [vertices, torch.stack([(vertices[a] + vertices[b]) / 2 for a, b in pairs])]
        )
    else:
        nodes = torch.tensor(coordinates[cell_type], dtype=torch.float64)
    element: Any = cls(torch.tensor([23]), torch.arange(len(nodes)).view(1, -1))
    element.set_materials(torchfea.materials.LinearElastic(5.0, 0.2))
    element.density = torch.tensor([2.0])
    element.initialize(nodes)
    u: torch.Tensor = (
        torch.arange(nodes.numel()).sin().view_as(nodes) * 0.017
    ).requires_grad_()
    direction: torch.Tensor = torch.arange(nodes.numel()).cos().view_as(nodes)
    force_index: Any
    force_value: Any
    idx: Any
    values: Any
    force_index, force_value, idx, values = element.structural_Force(u)
    part: Part = torchfea.Part(nodes)
    part.add_element(element, "solid")
    torch.testing.assert_close(
        part.structural_stiffness(u), (force_index, force_value, idx, values)
    )
    torch.testing.assert_close(part.structural_force(u), (force_index, force_value))
    torch.testing.assert_close(part.potential_energy(u), element.potential_Energy(u))
    torch.testing.assert_close(part.get_mass_matrix(), element.get_mass_matrix())
    force: torch.Tensor = (
        torch.zeros_like(u).flatten().scatter_add(0, force_index, force_value)
    )
    d_energy: torch.Tensor
    (d_energy,) = torch.autograd.grad(element.potential_Energy(u), u, create_graph=True)
    torch.testing.assert_close(force, d_energy.flatten())
    size: tuple[int, int] = (u.numel(), u.numel())
    stiffness: torch.Tensor = torch.sparse_coo_tensor(
        idx, values, size, check_invariants=True
    ).to_dense()
    d_force: torch.Tensor
    (d_force,) = torch.autograd.grad((d_energy * direction).sum(), u)
    torch.testing.assert_close(stiffness @ direction.flatten(), d_force.flatten())
    mass_index: Any
    mass_values: Any
    mass_index, mass_values = element.get_mass_matrix()
    mass: torch.Tensor = torch.sparse_coo_tensor(
        mass_index, mass_values, size, check_invariants=True
    ).to_dense()
    torch.testing.assert_close(mass.sum(), 6 * element.get_volumn())
    surf: Any = element.extract_surface(0, [23])[0]
    surf.initialize(SimpleNamespace(nodes=nodes))
    coord: torch.Tensor = torch.tensor([0.21, 0.17], requires_grad=True)
    val: Any
    grad: Any
    hess: Any
    val, grad, hess = surf.evaluate_shape_functions(coord)
    for axis in range(2):
        actual: Any = torch.autograd.functional.jacobian(
            lambda x, axis=axis: surf.evaluate_shape_functions(x)[1][axis], coord
        )
        torch.testing.assert_close(actual.T, hess[axis])
    torch.testing.assert_close(val.sum(), val.new_tensor(1))
    torch.testing.assert_close(grad.sum(-1), torch.zeros_like(coord))


def test_equilibrium_load_jacobian() -> None:
    """Checks the reduced pressure derivative against the differentiated equilibrium residual."""
    model: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.06, "p")
    result: BaseResult = model.solve(need_jacobian=True)
    force: Any
    k_index: Any
    k_value: Any
    force, k_index, k_value = model.solver.get_stiffness_matrix(result.GC)
    stiffness: torch.Tensor = torch.sparse_coo_tensor(
        k_index, k_value, (force.numel(), force.numel())
    ).to_dense()

    def residual(value: Any) -> torch.Tensor:
        """
        Residual.

        Args:
            value: Value to store or convert.

        Returns:
            Residual.
        """
        model.assembly.get_load("p").parameters = value
        return model.assembly.assemble_force(result.GC)

    pressure: torch.Tensor = torch.tensor(0.06, requires_grad=True)
    derivative: Any = torch.autograd.functional.jacobian(residual, pressure)
    torch.testing.assert_close(stiffness @ result.jacobian["p"][:, 0], -derivative)


def test_assembled_tangent_values_retain_shape_derivatives() -> None:
    """Checks a JVP through the assembled COO values against a geometry perturbation."""
    model = torchfea.FEAController.from_inp(Path(__file__).with_name("pressure_tetra.inp"))
    model.fix_nodes("Tet", "Fixed")
    part = model.assembly.get_part("Tet")
    reference = part.nodes
    state = reference.new_tensor([0.01, 0.02, -0.03])

    def tangent_values(height_scale: torch.Tensor) -> torch.Tensor:
        """Returns tangent values with the mesh scaled along the third coordinate.

        Args:
            height_scale: Multiplicative change in reference height.

        Returns:
            Assembled COO values in their original entry order.
        """
        scale = torch.cat([height_scale.new_ones(2), height_scale.reshape(1)])
        part.nodes = reference * scale
        return model.assembly.assemble_Stiffness_Matrix(GC=state)[2]

    height = reference.new_tensor(1.05)
    _, derivative = torch.autograd.functional.jvp(tangent_values, height, torch.ones_like(height))
    step = 1e-5
    expected = (tangent_values(height + step) - tangent_values(height - step)) / (2 * step)
    assert expected.abs().max() > 0
    torch.testing.assert_close(derivative, expected, rtol=1e-6, atol=1e-8)


def test_jacobian_reuses_the_solved_tangent_after_geometry_changes() -> None:
    """Rebuild and reuse the saved equilibrium's factors after editing the live mesh."""
    model: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.04, "p")
    result: StaticResult = model.solve(need_jacobian=True)
    expected: torch.Tensor = result.jacobian["p"].clone()
    result.remove_stored_factorization()
    part: Part = model.assembly.get_part("Tet")
    part.nodes = part.nodes * 1.2

    rebuilt: torch.Tensor = model.solver.get_jacobian(result, ["p"])["p"]
    torch.testing.assert_close(rebuilt, expected)
    factors: SparseSolver | None = result.K_solver
    assert factors is not None
    assert model.solver.get_jacobian(result, []) == {}
    torch.testing.assert_close(model.solver.get_jacobian(result)["p"], expected)
    assert result.K_solver is factors


def test_load_jacobian_sensitivity_at_two_equilibria(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Checks a mixed second derivative from a pair of pressure states against reassembly.

    Args:
        caplog: Captured Python log records.
    """
    model: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.04, "p")
    reference: torch.Tensor = model.assembly.get_part("Tet").nodes

    def apply(assembly: Assembly, shape: tuple[int, ...]) -> None:
        """
        Apply.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            shape: Dimensions of the array in storage order.
        """
        assembly.get_part("Tet").nodes = reference * torch.stack(
            [shape.new_ones(()), shape.new_ones(()), shape]
        )

    def solve_pair(shape: torch.Tensor) -> list[StaticResult]:
        """
        Solve pair.

        Args:
            shape: Dimensions of the array in storage order.

        Returns:
            The two equilibrium states in load order.
        """
        apply(model.assembly, shape)
        results: list[StaticResult] = []
        for value in (0.04, 0.07):
            model.assembly.get_load("p").parameters = value
            results.append(model.solve(need_jacobian=True))
        return results

    def objective(results: list[StaticResult], assembly: Assembly) -> torch.Tensor:
        """
        Objective.

        Args:
            results: Equilibrium states in objective evaluation order.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Objective.
        """
        return sum(r.jacobian["p"][-1, 0] * r.GC[-1] for r in results)

    shape: torch.Tensor = torch.tensor(1.05)
    states: list[StaticResult] = solve_pair(shape)
    caplog.set_level("INFO", logger="torchfea.solver.static.solver")
    actual: Any = model.solver.get_jacobian_sensitivity_multistep(
        states, shape, ["p"], apply, objective
    )
    assert caplog.messages == [
        "Computing Jacobian sensitivity for each step:",
        " -Step 0/2 sensitivity computed.\r",
        " -Step 1/2 sensitivity computed.",
        " -Step 2/2 sensitivity computed.",
        "All steps sensitivity computation completed.",
    ]
    step: float = 1e-4
    expected: torch.Tensor = (
        objective(solve_pair(shape + step), model.assembly)
        - objective(solve_pair(shape - step), model.assembly)
    ) / (2 * step)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-8)


def test_legacy_result_fields(tmp_path: Path) -> None:
    """
    Constructs, persists and restores a result with the original Python data representation.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    conditions: WorkCondition = torchfea.WorkCondition()
    conditions.load_info["p"] = torch.tensor([0.05])
    result: StaticResult = torchfea.solver.StaticResult(
        torch.tensor([0.25]),
        conditions,
        time_items={"linear": [0.1]},
        model_hash="81726354",
    )
    path: Path = tmp_path / "fields.npz"
    result.save(path)
    loaded: StaticResult = torchfea.solver.StaticResult.load(path)
    assert loaded.time_items == result.time_items
    assert loaded.model_hash == result.model_hash
    torch.testing.assert_close(
        loaded.work_conditions.load_info["p"], conditions.load_info["p"]
    )


def test_material_design_and_archive(tmp_path: Path) -> None:
    """
    Checks native material replacement, a constitutive design adjoint and archive replay.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    fe: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.07, "p")

    def apply(assembly: Assembly, parameter: float | torch.Tensor) -> None:
        """
        Apply.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            parameter: Coefficient supplied to the model or native kernel.
        """
        material: Yeoh = torchfea.materials.Yeoh(parameter, 0.01, 0.001, 4.5)
        assembly.get_part("Tet").elems["C3D4"].set_materials({"rubber": material})

    def objective(result: StaticResult, assembly: Assembly) -> torch.Tensor:
        """
        Objective.

        Args:
            result: Saved equilibrium state.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Objective.
        """
        return result.GC[-1]

    scalar: torch.Tensor = torch.tensor(0.23)
    apply(fe.assembly, scalar)
    base: BaseResult = fe.solve()
    gradient: Any = fe.solver.get_sensitivity(base, scalar, apply, objective)
    path: Path = tmp_path / "model.npz"
    fe.save_model(path)
    restored: FEAController = torchfea.FEAController.load_model(path)
    torch.testing.assert_close(restored.solve().GC, base.GC, atol=1e-10, rtol=1e-8)
    law: Materials_Base = (
        restored.assembly.get_part("Tet").elems["C3D4"].materials["rubber"]
    )
    torch.testing.assert_close(law.c1, scalar)
    step: float = 1e-4
    values: list[Any] = []
    for perturbed in (scalar - step, scalar + step):
        apply(fe.assembly, perturbed)
        values.append(fe.solve().GC[-1])
    torch.testing.assert_close(
        gradient, (values[1] - values[0]) / (2 * step), rtol=3e-4, atol=2e-8
    )


def test_body_and_reference_loads_with_edited_node_sets(tmp_path: Path) -> None:
    """
    Check body and reference loads with edited node sets.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """
    fe: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    assembly: Assembly = fe.assembly
    part: Part = assembly.get_part("Tet")
    part.add_node_set("base", part.set_nodes["Fixed"].copy())
    part.add_node_set("tip", torch.tensor([3]))
    part.delete_node_set("Fixed")
    fe.fix_nodes("Tet", "base")
    rp: str = assembly.add_reference_point(torchfea.ReferencePoint([0, 0, 1]), "tip RP")
    assembly.add_constraint(torchfea.constraints.Couple("Tet", "tip", rp))
    assembly.add_boundary(torchfea.boundarys.Boundary_Condition_RP(rp, [3, 4, 5]))
    body: BodyForce = torchfea.loads.BodyForce("Tet", "C3D4", [0.0, 0.0, 0.012])
    assembly.add_load(body, "body")
    assembly.add_load(
        torchfea.loads.Concentrate_Force(rp, [0.001, 0.0, 0.002]), "force"
    )
    assembly.add_load(torchfea.loads.Moment(rp, [0.0, 0.0, 0.003]), "moment")
    zeros: torch.Tensor = torch.zeros(3)
    residual: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor
    residual, indices, values = assembly.assemble_Stiffness_Matrix(GC=zeros)
    torch.testing.assert_close(residual, torch.tensor([-0.001, 0, -0.002 - 0.012 / 24]))
    result: BaseResult = fe.solve(zeros, True, need_jacobian=True, tolerance=1e-12)
    assert result.converged and result.jacobian["body"].shape == (3, 3)
    assert torch.count_nonzero(result.jacobian["body"]) == 0
    assert torch.count_nonzero(result.jacobian["moment"]) == 0
    _, indices, values = assembly.assemble_Stiffness_Matrix(GC=result.GC)
    tangent: torch.Tensor = torch.sparse_coo_tensor(indices, values, (3, 3)).to_dense()
    torch.testing.assert_close(tangent @ result.jacobian["force"], torch.eye(3))
    path: Path = tmp_path / "mixed.npz"
    fe.save_model(path)
    replay: FEAController = torchfea.load_model(path)
    assert set(replay.assembly.get_part("Tet").set_nodes) == set(part.set_nodes)
    torch.testing.assert_close(replay.solve(result.GC, tolerance=1e-12).GC, result.GC)
    body.parameters = [0.0, 0.0, 0.024]
    assert fe.solve(tolerance=1e-12).GC[-1] > result.GC[-1]


DYNAMIC_REFERENCE: dict[bool, list[list[float]]] = {
    True: [
        [-5.995163565801037e-24, 1.3322628334037056e-24, -1.2798955583031267e-07],
        [-3.3306378989930117e-21, 1.3322628334037057e-21, -6.399216692598214e-05],
        [6.661553973652008e-19, 1.3322628334037056e-18, -0.015994778021651584],
    ],
    False: [
        [-9.592326931656318e-29, 3.1974423107362797e-29, -1.9199999975767234e-12],
        [-9.325873405009588e-24, 7.993605777070913e-24, -2.5599999963441784e-07],
        [1.3322676298955117e-18, 1.9984014442101738e-18, -0.015999999921663552],
    ],
}


@pytest.mark.parametrize("implicit", [True, False])
def test_dynamic_state_histories(
    implicit: bool, capfd: pytest.CaptureFixture[str]
) -> None:
    """
    Check the two stepping schemes against the reference tetrahedron histories.

    Args:
        implicit: Whether to run the implicit integration case.
        capfd: Captured output from the native file descriptors.
    """
    text: str = (
        Path(__file__).with_name("pressure_tetra.inp").read_text()
        + "\n*Density\n2.0,\n"
    )
    fe: FEAController = torchfea.from_inp(torchfea.FEA_INP.from_text(text))
    fe.fix_nodes("Tet", "Fixed")
    fe.add_pressure("Tet", "Loaded", 0.002)
    if implicit:
        fe.solver = torchfea.solver.DynamicImplicitSolver(
            deltaT=0.002, time_end=0.005, tol_error=1e-9
        )
    else:
        fe.solver = torchfea.solver.DynamicExplicitSolver(
            time_end=1.9e-5, time_per_storage=1e-5
        )
    result: BaseResult = fe.solve()
    lines: list[str] = capfd.readouterr().out.splitlines()
    banner: str = "-" * 24
    if implicit:
        assert lines[0:2] == [
            f"{banner} FEA Step 1 {banner}",
            "time:0.00000000, deltaT:0.00200000",
        ]
        assert lines[2].split() == [
            "iter",
            "alpha",
            "total",
            "energy",
            "error",
            "assemble",
            "linearEQ",
            "line",
            "search",
            "step",
        ]
        assert lines.count(f"{banner} FEA Continued {banner} ") == 3
        assert lines[-3:] == [
            "max_error:3.3333e-04",
            f"{banner} FEA Finished {banner} ",
            "",
        ]
    else:
        assert lines[:3] == [
            "Estimated critical timestep: 4.0000e-06 s",
            "Critical timestep estimated: 4.0000e-06 s",
            f"{banner} Explicit FEA Finished {banner}",
        ]
        assert len(lines) == 4 and lines[-1].startswith("Total steps: 5, Total time:")
    expected: list[list[float]] = DYNAMIC_REFERENCE[implicit]
    torch.testing.assert_close(
        torch.stack([result.GC_list[-1], result.GV_list[-1], result.GA_list[-1]]),
        torch.tensor(expected),
        rtol=1e-8,
        atol=1e-14,
    )
    assert result.time_list == pytest.approx(
        [0, 0.002, 0.004, 0.006] if implicit else [0, 4e-6, 12e-6, 20e-6]
    )


def test_solver_initial_coordinates_and_strict_tolerance() -> None:
    """Check solver initial coordinates and strict tolerance."""
    model: FEAController = torchfea.FEAController.from_inp(
        Path(__file__).with_name("pressure_tetra.inp")
    )
    model.fix_nodes("Tet", "Fixed")
    model.add_pressure("Tet", "Loaded", 0.06, "load")
    model.solver.tol_error = 1e-12
    original: BaseResult = model.solve()
    assert original.converged
    tight: BaseResult = model.solve(original.GC, False, tolerance=1e-12)
    force: torch.Tensor = model.assembly.assemble_force(GC=tight.GC)
    torch.testing.assert_close(
        force, model.assembly.assemble_force(model.GC2RGC(tight.GC))
    )
    assert tight.converged and force.abs().max() <= 1e-12
    torch.testing.assert_close(
        tight.GC, model.solver.solve(tight.GC, True, tolerance=1e-12).GC
    )
    with pytest.raises(TypeError):
        model.solve(pressures=torch.tensor([0.06]))


def test_quadratic_mesh_preserves_shared_edges_and_node_gradients(
    tmp_path: Path,
) -> None:
    """Check public mesh elevation and INP export on oppositely oriented shared edges.

    Args:
        tmp_path: Temporary directory for the exported quadratic mesh.
    """
    nodes: torch.Tensor = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    part: Part = torchfea.Part(nodes)
    for name, label, row in (("upper", 4, [0, 1, 2, 3]), ("lower", 12, [1, 0, 2, 4])):
        part.add_element(
            torchfea.elements.C3D4(torch.tensor([label]), torch.tensor([row])), name
        )
    part.set_nodes["edge"] = torch.tensor([0, 1]).numpy()
    part.convert_linear_to_quadratic_elements(["upper", "lower"], ["upper", "lower"])
    midpoint: int = part.mid_pt_idxmap[1, 0]
    assert part.mid_pt_idxmap[0, 1] == midpoint
    assert part.nodes.shape == (14, 3)
    assert list(part.set_nodes["edge"]) == [0, 1, midpoint]
    for element in part.elems.values():
        assert element._elems[0, 4].item() == midpoint
    gradient: torch.Tensor
    (gradient,) = torch.autograd.grad(part.nodes[midpoint].sum(), nodes)
    expected: torch.Tensor = torch.zeros_like(nodes)
    expected[:2] = 0.5
    torch.testing.assert_close(gradient, expected)
    merged: Any = torchfea.elements.C3D10(
        torch.tensor([4, 12]), torch.cat([e._elems for e in part.elems.values()])
    )
    assert sum(len(rows) for rows, _ in merged.extract_boundary_surface_set()) == 6
    assert len(merged.extract_surface(0, torch.tensor([12]))) == 1
    path: Path = tmp_path / "quadratic.inp"
    part.export_inp(str(path), "paired")
    document: torchfea.FEA_INP = torchfea.FEA_INP()
    document.read_inp(path)
    assert len(document.part[0].nodes) == len(part.nodes)
    assert document.part[0].elements[0].element_type == "C3D10"
    assert document.to_text() == path.read_text()
