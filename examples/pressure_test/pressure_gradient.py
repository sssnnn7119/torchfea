"""求解 C3D4 静力平衡，用离散伴随法计算节点位移均方值对压力的导数。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import torch
import torchfea


def main() -> None:
    """Builds the pressure model and differentiates the converged equilibrium."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda", help="内部计算设备：cuda、cuda:N 或 cpu"
    )
    compute_device: str = parser.parse_args().device
    torchfea.enable_logging()
    fem: torchfea.FEA_INP = torchfea.FEA_INP()
    fem.read_inp(Path(__file__).resolve().parents[1] / "models" / "C3D4.inp")
    fe: torchfea.FEAController = torchfea.from_inp(fem)
    fe.solver = torchfea.solver.StaticImplicitSolver(
        tol_error=1e-8, device=compute_device
    )

    instance: str = "final_model"
    pressure: torch.Tensor = torch.tensor(0.06, dtype=torch.float64, device="cpu")
    load_name: str = fe.assembly.add_load(
        torchfea.loads.Pressure(instance, "surface_1_All", pressure), name="pressure-1"
    )
    fe.assembly.add_boundary(
        torchfea.boundarys.Boundary_Condition(instance, "surface_0_Bottom")
    )
    head: str = fe.assembly.add_reference_point(
        torchfea.ReferencePoint([0.0, 0.0, 80.0])
    )
    fe.assembly.add_constraint(
        torchfea.constraints.Couple(instance, "surface_0_Head", head)
    )

    result: torchfea.solver.StaticResult = cast(
        torchfea.solver.StaticResult, fe.solve()
    )

    def apply_pressure(assembly: torchfea.Assembly, design_vars: torch.Tensor) -> None:
        """
        Maps the design variable to the registered pressure.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
            design_vars: Design tensor with respect to which the objective is
                differentiated.
        """
        load: torchfea.loads.Pressure = cast(
            torchfea.loads.Pressure, assembly.get_load(load_name)
        )
        load.parameters = design_vars

    def mean_squared_displacement(
        fe_result: torchfea.solver.StaticResult, assembly: torchfea.Assembly
    ) -> torch.Tensor:
        """
        Returns the scalar objective evaluated at equilibrium.

        Args:
            fe_result: Equilibrium state at which to evaluate the derivative.
            assembly: Assembly providing the model geometry and registered objects.

        Returns:
            Scalar objective evaluated at equilibrium.
        """
        return fe_result.displacement.square().mean()

    gradient: torch.Tensor = fe.solver.get_sensitivity(
        result, pressure, apply_pressure, mean_squared_displacement
    )
    print(
        f"计算设备 = {compute_device}，位移设备 = {result.displacement.device}，梯度设备 = {gradient.device}"
    )
    print(f"节点位移形状 = {tuple(result.displacement.shape)}")
    print(f"mean(u²) = {mean_squared_displacement(result, fe.assembly).item():.10f}")
    print(f"d mean(u²) / dp = {gradient.item():.10f}")


if __name__ == "__main__":
    main()
