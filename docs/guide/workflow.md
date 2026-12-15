# C3D4 单元受压下的参考点转角与灵敏度

[说明书目录](../README.md) · [控制器与组件](controller.md) · [求解器](solver.md) · [灵敏度](sensitivity.md)

本算例采用一个四节点四面体单元（C3D4）。在单元侧面施加压力，通过刚性耦合约束计算参考点绕 Y 轴的平衡转角，并求该转角对压力和四个节点初始坐标的导数。

在仓库根目录使用[已安装 TorchFEA 的 Python 环境](../../README.zh-CN.md#安装-python-包)，按顺序执行本页 Python 代码。计算使用 CPU，文件保存到 `build/example/manual/`。长度、力和应力采用一致的单位制，角度用弧度。

```mermaid
flowchart TD
    A["网格、材料、集合和曲面"] --> B["AssemblyDefinition 记录实例、约束和载荷作用位置"]
    B --> C["FEAController.initialize 分配自由度"]
    D["WorkCondition 给出每步的绝对载荷"] --> E["StaticImplicitSolver 注册工况树"]
    C --> F["FEAController.solve 准备各设备装配"]
    E --> F
    F --> G["分配就绪工况，增量加载，求解平衡"]
    G --> H["StaticResult 记录工况状态及收敛工况的 GC"]
    H --> I["gc_to_rgc 恢复完整位移和转角"]
    B --> J["StaticSensitivityAnalyzer 重建 CPU 装配并求导"]
    H --> J
    H --> K["保存 .tres，配合 .tfea 重放"]
```

## 1. 零件网格、材料与曲面定义

`PartDefinition` 包含节点坐标、单元连接关系、材料、节点集和曲面。四面体的顶点为原点及三个坐标轴上的单位点，底面位于 `z = 0`。局部面编号从 0 开始，`("solid", [0], 2)` 指定 `solid` 单元块中第 0 个单元的第 2 号局部面。面法向由局部面节点顺序确定。

```python
from pathlib import Path

import torch
import torchfea as fe

output = Path("build/example/manual")
output.mkdir(parents=True, exist_ok=True)
mesh = fe.PartDefinition(
    fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
)
rubber = fe.NeoHookeanDefinition(fe.NeoHookeanParameters(0.45, 4.5))
mesh.add_element(fe.C3D4Definition([[0, 1, 2, 3]], rubber), "solid")
mesh.add_node_set([0, 1, 2], "base")
mesh.add_node_set([3], "tip")
mesh.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "face")
```

采用 INP 网格时，`fe.FeaInp.from_inp(path).to_part(name)` 返回指定零件的定义。实例、边界条件和载荷通过零件名、节点集名和曲面名引用相应对象。详见[零件与单元](part.md)和[文件转换](io.md)。

## 2. 实例放置、刚性耦合与自由度分配

`final_model-1` 为零件 `final_model` 的实例。底面三个节点固定，节点 3 与位于 `(1, 0, 1)` 的参考点 `RP1` 刚性耦合。节点 3 相对参考点的初始位置向量为 `[-1, 0, 0]`。

```python
assembly = fe.AssemblyDefinition()
assembly.add_part(mesh, "final_model")
assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model-1")
assembly.add_reference_point(
    fe.ReferencePointDefinition(fe.ReferencePointParameters([1, 0, 1])), "RP1"
)
assembly.add_constraint(fe.CoupleDefinition("final_model-1", "tip", "RP1"), "tie")
assembly.add_boundary(fe.BoundaryConditionDefinition("final_model-1", "base"), "fixed")
assembly.add_boundary(fe.BoundaryConditionRpDefinition("RP1", (0, 1, 2, 3, 5)), "hinge")
assembly.add_load(fe.PressureDefinition("final_model-1", "face"), "pressure")

controller = fe.FEAController(assembly, fe.StaticOptions(tolerance=1e-12))
model = controller.initialize()
print(model.get_num_rgc_dofs(), model.get_num_gc_dofs(), model.get_rgc_slice("RP1"))
```

输出为 `18 1 (12, 18)`。完整广义位移向量 RGC 包含 12 个节点平移分量和 6 个参考点分量。底面边界条件固定 9 个分量，参考点边界条件固定 5 个分量，刚性耦合确定节点 3 的全部平移分量。参考点绕 Y 轴的转角是唯一的独立自由度，对应 `rgc[16]` 和 `gc[0]`。

`initialize()` 完成装配初始化和自由度编号。首次调用 `solve()` 时，控制器自动初始化尚未构建的装配。再次调用 `initialize()` 会根据当前定义重建装配并清空已有求解结果。

## 3. 工况注册与静力求解

`PressureDefinition` 指定受压面，`PressureParameters` 给出各工况的目标压力。二者通过载荷名 `pressure` 关联。加载路径依次为预压、加压和卸载。

```python
for name, target, parent in [
    ("preload", 0.005, None),
    ("bend", 0.01, "preload"),
    ("release", 0.0, "bend"),
]:
    step = fe.WorkCondition(name, {"pressure": fe.PressureParameters(target)})
    controller.solver.add_step(step, parent=parent)

controller.save_model(output / "tetra.tfea")
results = controller.solve()
for result in results:
    print(result.name, result.converged, result.backend)

bend = controller.solver.get_result("bend")
assert bend.converged
bend.save(output / "bend.tres")
```

`bend` 以 `preload` 的平衡位移为初值，压力从 0.005 增至 0.01。`release` 以 `bend` 的平衡位移为初值，压力降至零。三个工况按父子依赖关系顺序执行。独立的根工况或同一父工况下的多个就绪子工况可并行求解。

## 4. 参考点转角提取与平衡残差计算

`gc_to_rgc(bend.gc)` 将独立广义位移展开为完整广义位移。`get_rgc_slice("RP1")` 返回参考点对应的左闭右开区间，前三个分量为平移，后三个分量为旋转向量。平衡残差按收敛工况的载荷和位移组装。

```python
begin, end = model.get_rgc_slice("RP1")
rgc = model.gc_to_rgc(bend.gc)
ry = rgc[begin + 4]
print("Ry", ry.item(), "rad")
torch.testing.assert_close(ry, bend.gc[0])

model.prepare()
model.apply(None, bend.work_condition)
residual = model.assemble_gc_force(bend.gc)
print("Residual norm", residual.norm().item())
```

`bend.work_condition` 保存与收敛位移对应的载荷。`get_rgc()` 读取最近一次计算的缓冲区，指定工况的后处理从该结果的 `gc` 出发。

## 5. 参考点转角对压力和节点坐标的导数

`get_jacobian()` 计算平衡状态下独立广义位移对载荷参数的偏导数。本算例包含一个独立自由度和一个标量压力参数，因此压力 Jacobian 的形状为 `[1, 1]`。形状灵敏度分析以四个节点的初始坐标为设计变量，梯度张量的形状为 `[4, 3]`。

```python
analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
jac = analyzer.get_jacobian("bend", "pressure")["bend"]["pressure"]
nodes = controller.definition.get_part("final_model").parameters.nodes


def apply_design(definition, coordinates):
    definition.get_part("final_model").parameters = fe.PartParameters(coordinates)


def rotation(states):
    state = states["bend"]
    assembly = state.apply()
    offset, _ = assembly.get_rgc_slice("RP1")
    return assembly.gc_to_rgc(state.gc)[offset + 4]


gradient = analyzer.get_sensitivity("bend", nodes, apply_design, rotation)
print("dRy/dp", jac.item())
print("dRy/dX", gradient)
```

工况 `bend` 在 CPU 上的参考结果为绕 Y 轴的转角 `−0.00196026 rad`、该转角对压力的导数 `−0.195973`，以及该转角对节点 3 初始 Z 坐标的偏导数 `−0.00195885`。

`gradient[3, 2]` 表示只改变顶点初始 Z 坐标时，平衡转角的一阶变化率。参考点位置保持固定。设计点改变后，更新模型定义，重新初始化和求解，再创建对应的分析器。

## 6. 模型加载与平衡状态恢复

`.tfea` 保存装配定义、求解选项、工况树和各工况的载荷参数。`.tres` 保存单个收敛工况的载荷、独立广义位移和求解信息。使用模型文件及对应的结果文件，可在独立进程中恢复该工况的平衡状态。

```python
from pathlib import Path

import torchfea as fe

output = Path("build/example/manual")
restored = fe.load_model(output / "tetra.tfea", devices="cpu")
model = restored.initialize()
result = fe.StaticResult.load(output / "bend.tres")
assert result.model_hash == restored.definition.get_model_hash()
offline = fe.StaticSensitivityAnalyzer(restored.definition, [result])
print(offline.get_jacobian("bend", "pressure")["bend"]["pressure"].item())
offset, _ = model.get_rgc_slice("RP1")
print(model.gc_to_rgc(result.gc)[offset + 4].item())
```

分析器直接使用存档的模型定义、目标工况和收敛位移。计算设计梯度时，沿用第 5 节的两个回调，调用 `offline.get_sensitivity(...)`。模型配对规则见[模型与结果存档](io.md)。

[软体执行器两步加压算例](sensitivity.md#两工况转角增量对节点坐标和材料参数的导数)使用 20,723 个节点和 94,240 个 C3D4 单元。目标为参考点 `RP1` 在 0.06 kPa 与 0.04 kPa 下绕 Y 轴的平衡转角之差。设计向量包含初始节点坐标和两个材料参数。各语言实现见 [C++ 内核](../../example/kernel/pressure_test.cpp)、[C 接口](../../example/c/pressure_test.c)和 [Python](../../example/python/pressure_test.py)。
