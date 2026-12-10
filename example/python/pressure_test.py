"""Run the same single-part pressure and geometry sensitivity case as the C/C++ examples."""

import csv
import sys
from pathlib import Path

import torch
import torchfea as fe


def main():
    """Solve pressure equilibrium and export all derivatives of the reference point's y rotation."""
    input_path = sys.argv[1] if len(sys.argv) > 1 else "example/models/C3D4.inp"
    sensitivity_path = (
        sys.argv[3] if len(sys.argv) > 3 else "build/pressure_sensitivity.csv"
    )
    Path(sensitivity_path).parent.mkdir(parents=True, exist_ok=True)
    device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
    fe.set_default_dtype(torch.float64)
    print(f"Python: {sys.executable}", flush=True)
    print(f"Torch: {torch.__version__}; device: {device}; dtype: {torch.get_default_dtype()}", flush=True)
    print(f"TorchFEA Python: {fe.__file__}", flush=True)
    print(f"TorchFEA native library: {fe.load_library()._name}", flush=True)
    print(fe.SparseSolver.pardiso_diagnostic(), flush=True)

    deck = fe.FeaInp()
    deck.read_inp(input_path)
    controller = deck.to_controller(False)
    assembly = controller.assembly
    zero_placement = torch.zeros(3, dtype=torch.float64)
    assembly.add_instance(
        fe.Instance("final_model", zero_placement, zero_placement), "final_model"
    )
    options = fe.StaticOptions()
    options.m_tol_error = 1e-8
    solver = fe.StaticImplicitSolver(options)
    controller.solver = solver
    assembly.add_load(fe.Pressure("final_model", "surface_1_All", 0.06), "pressure-1")
    assembly.add_boundary(
        fe.BoundaryCondition("final_model", "surface_0_Bottom"), "fixed-bottom"
    )
    assembly.add_reference_point(
        fe.ReferencePoint(torch.tensor([0.0, 0.0, 80.0])), "head-rp"
    )
    assembly.add_constraint(
        fe.Couple("final_model", "surface_0_Head", "head-rp"), "head-couple"
    )

    controller.initialize()
    controller.change_device(device)
    try:
        result = controller.solve(initialize=False)
    finally:
        print(f"Last Newton linear solver backend: {solver.linear_solver_backend}", flush=True)
    print(f"Converged: {'yes' if result.converged else 'no'}")
    if not result.converged:
        return 1
    if len(sys.argv) > 2:
        result.save(sys.argv[2])
    print(f"Head reference-point rotation about y: {result.gc[-2].item():.12g} rad")

    design_vars = assembly.get_part("final_model").nodes

    def apply_node_coordinates(p_assembly, p_design_vars):
        """Assign the local differentiable coordinate Tensor to the single part."""
        p_assembly.get_part("final_model").nodes = p_design_vars

    def reference_rotation(p_result, p_assembly):
        """Return GC[-2], retaining its local equilibrium differentiation graph."""
        return p_result.gc[-2]

    gradient = solver.get_sensitivity(
        result, design_vars, apply_node_coordinates, reference_rotation
    )
    coordinates = design_vars.detach().cpu().tolist()
    derivatives = gradient.cpu().tolist()
    with Path(sensitivity_path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["part", "node_index", "x", "y", "z", "dRy_dx", "dRy_dy", "dRy_dz"]
        )
        for node_index, (coordinate, derivative) in enumerate(
            zip(coordinates, derivatives)
        ):
            writer.writerow(["final_model", node_index, *coordinate, *derivative])
    print(f"Saved sensitivities for {len(coordinates)} nodes to {sensitivity_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
