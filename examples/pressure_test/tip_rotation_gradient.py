"""计算受压驱动器末端参考点的转动对零件节点坐标的雅可比。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import torch
import torchfea


def tip_rotation(
    assembly: torchfea.Assembly, gc: torch.Tensor, reference_name: str
) -> torch.Tensor:
    """Returns the rotation vector of a named reference point after equilibrium.

    Args:
        assembly: Initialized assembly containing the reference point.
        gc: Equilibrium coordinates in reduced DOF order.
        reference_name: Registered name of the reference point.

    Returns:
        Rotation vector in radians, with its three components in XYZ order.
    """
    # The redundant fields store instances first, followed by reference points.
    reference_index = list(assembly.get_reference_points()).index(reference_name)
    block_index = len(assembly.get_instances()) + reference_index
    return assembly.get_RGC(gc)[block_index][3:6]


def main() -> None:
    """Computes all node derivatives and checks selected columns by central differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="内部计算设备，例如 cpu 或 cuda:0")
    parser.add_argument("--output", type=Path, help="保存转动向量、节点坐标和雅可比的 .pt 文件")
    options = parser.parse_args()

    model_path = Path(__file__).resolve().parents[1] / "models" / "C3D4.inp"
    controller = torchfea.FEAController.from_inp(model_path)
    assembly = controller.assembly
    tolerance = 1e-8
    controller.solver = torchfea.solver.StaticImplicitSolver(
        tol_error=tolerance, device=options.device
    )

    instance_name = "final_model"
    part = assembly.get_part(assembly.get_instance(instance_name).part_name)
    controller.add_pressure(instance_name, "surface_1_All", 0.06, name="pressure-1")
    controller.fix_nodes(instance_name, "surface_0_Bottom")
    reference_name = assembly.add_reference_point(
        torchfea.ReferencePoint([0.0, 0.0, 70.0]), name="actuator_tip"
    )
    assembly.add_constraint(
        torchfea.constraints.Couple(instance_name, "surface_0_Head", reference_name)
    )

    nodes = part.nodes.detach().clone().requires_grad_(True)
    part.nodes = nodes
    result = cast(torchfea.solver.StaticResult, controller.solve(tolerance=tolerance))
    if not result.converged:
        raise RuntimeError("The actuator equilibrium did not converge at full pressure")
    rotation = tip_rotation(assembly, result.GC, reference_name)
    rotation_jacobian = torch.stack(
        [
            torch.autograd.grad(component, nodes, retain_graph=axis < 2)[0]
            for axis, component in enumerate(rotation.unbind())
        ]
    )
    if not torch.isfinite(rotation_jacobian).all():
        raise RuntimeError("The node derivatives contain nonfinite values")

    print(f"末端转动向量（rad） = {rotation.tolist()}")
    print(f"节点坐标雅可比形状 = {tuple(rotation_jacobian.shape)}")

    # Check the most sensitive node coordinate for each rotation component.
    columns = rotation_jacobian.flatten(1).abs().argmax(dim=1).unique().tolist()
    step = 1e-3
    with torch.no_grad():
        for column in columns:
            node_index, coordinate_axis = divmod(column, nodes.shape[1])
            perturbed_rotations = []
            for increment in (step, -step):
                perturbed_nodes = nodes.detach().clone()
                perturbed_nodes[node_index, coordinate_axis] += increment
                part.nodes = perturbed_nodes
                perturbed_result = cast(
                    torchfea.solver.StaticResult,
                    controller.solve(GC0=result.GC.detach(), tolerance=tolerance),
                )
                if not perturbed_result.converged:
                    raise RuntimeError("A perturbed equilibrium did not converge at full pressure")
                perturbed_rotations.append(
                    tip_rotation(assembly, perturbed_result.GC, reference_name)
                )

            difference = (perturbed_rotations[0] - perturbed_rotations[1]) / (2 * step)
            derivative = rotation_jacobian[:, node_index, coordinate_axis]
            torch.testing.assert_close(derivative, difference, rtol=2e-3, atol=2e-7)
            max_error = (derivative - difference).abs().max().item()
            print(f"节点行 {node_index}，坐标轴 {coordinate_axis}，差分最大绝对误差 = {max_error:.3e}")

    if options.output is not None:
        torch.save(
            {
                "nodes": nodes.detach(),
                "tip_rotation": rotation.detach(),
                "d_rotation_d_nodes": rotation_jacobian,
            },
            options.output,
        )


if __name__ == "__main__":
    main()
