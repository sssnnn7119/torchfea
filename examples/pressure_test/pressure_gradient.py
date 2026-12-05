"""求解 C3D4 压力算例，并计算节点位移分量的均方值对压力的导数。"""

from pathlib import Path

import torch
from torchfea import FEAController


def main():
    mesh = Path(__file__).resolve().parents[1] / "models" / "C3D4.inp"
    model = FEAController.from_inp(mesh)

    instance = "final_model"
    model.fix_nodes(instance, node_set="surface_0_Bottom")
    head = model.add_reference_point(location=[0.0, 0.0, 80.0])
    model.couple(instance, node_set="surface_0_Head", reference_point=head)

    pressure_value = 0.06
    model.add_pressure(
        instance, surface="surface_1_All", value=pressure_value, name="pressure-1"
    )

    # add_pressure 登记载荷及默认值。传给 solve 的张量是本次求解的可微压力。
    pressure = torch.tensor(pressure_value, dtype=torch.float64, requires_grad=True)
    displacement = model.solve(pressures=pressure, tolerance=1e-8)
    mean_squared_displacement = displacement.square().mean()
    # PyTorch 将目标对节点位移的梯度传给 C++，由收敛平衡态的伴随方程求压力梯度。
    mean_squared_displacement.backward()

    print(f"节点位移形状 = {tuple(displacement.shape)}")
    print(f"mean(u²) = {mean_squared_displacement.item():.10f}")
    print(f"d mean(u²) / dp = {pressure.grad.item():.10f}")


if __name__ == "__main__":
    main()
