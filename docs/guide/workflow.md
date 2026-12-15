# 从四面体到参考点转角

[说明书目录](../README.md) · [控制器与组件](controller.md) · [求解器](solver.md) · [灵敏度](sensitivity.md)

四节点四面体在面压力下带动参考点绕 Y 轴转动。求解结果包括转角、转角对压力的导数和转角对四个节点初始坐标的梯度。

在仓库根目录使用[已安装 TorchFEA 的 Python 环境](../../README.zh-CN.md#安装-python-包)，按顺序执行本页 Python 代码。计算使用 CPU，文件保存到 `build/example/manual/`。长度、力和应力采用一致的单位制，角度用弧度。

```mermaid
flowchart TD
    A["网格、材料、集合和曲面"] --> B["AssemblyDefinition 记录实例、约束和载荷作用位置"]
    B --> C["FEAController.initialize 分配自由度"]
    D["WorkCondition 给出每步的绝对载荷"] --> E["StaticImplicitSolver 注册工况树"]
    C --> F["FEAController.solve 准备各设备装配"]
    E --> F
    F --> G["分配就绪工况，增量加载，求解平衡"]
    G --> H["StaticResult 保存每一步的 GC 和状态"]
    H --> I["gc_to_rgc 恢复完整位移和转角"]
    B --> J["StaticSensitivityAnalyzer 重建 CPU 装配并求导"]
    H --> J
    H --> K["保存 .tres，配合 .tfea 重放"]
```

## 1. 建立一个零件

在 `PartDefinition` 中定义原始节点、单元、材料和选区。这里坐标轴上的三个点与原点构成单位四面体，底面在 `z = 0`。面号从零开始，`("solid", [0], 2)` 选中 `solid` 的第一个单元的第三个局部面。面法向由单元的局部面节点顺序确定。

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

如果已有 INP 文件，可用 `fe.FeaInp.from_inp(path).to_part(name)` 得到同类对象。后面的实例、边界和载荷要引用导入零件的实际集合名。详见[零件与单元](part.md)和[文件转换](io.md)。

## 2. 放置实例并确定自由度

`final_model` 是可复用的零件，`final_model-1` 是它在装配中的一次放置。固定底面三个节点，将顶点耦合到位于 `(1,0,1)` 的参考点。顶点与参考点相距一个长度单位，因此绕 Y 轴旋转会移动顶点。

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

得到 `18 1 (12, 18)`。完整向量 RGC 包含 4 × 3 个节点平移分量和参考点的 6 个分量。底面固定 9 个，耦合关系决定顶点的 3 个，铰支边界固定参考点的 5 个，只剩参考点绕 Y 轴的转角。这个分量在 RGC 中的索引为 `12 + 4`，在约化向量 GC 中的索引为 0。

这里显式调用 `initialize()` 是为了提前检查编号。首次 `solve()` 也可以完成初始化。模型已经存在时，再次初始化会按定义重建装配并清空求解结果。

## 3. 注册工况并求解

`PressureDefinition` 确定受压面，`PressureParameters` 确定目标压力。工况以载荷注册名 `pressure` 将两者关联。让加载从预压走到目标压力，再卸载至零。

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
    print(result.name, result.converged, result.factor, result.backend)

bend = controller.solver.get_result("bend")
assert bend.converged
bend.save(output / "bend.tres")
```

`bend` 从预压的已接受解起步，目标为 `0.01`。`release` 的目标是零，父工况为 `bend`。这三个步骤有先后依赖。另建独立的根工况或同一父工况的多个子分支，才能让多个工作线程同时处理就绪任务。

## 4. 读取响应并检查平衡

取指定结果的 `gc` 恢复完整位移。`get_rgc_slice()` 返回左闭右开的范围，参考点的前 3 项是平移，后 3 项是旋转向量。需要重新组装力时，先在常驻装配上准备几何并重放该结果的工况。

```python
begin, end = model.get_rgc_slice("RP1")
rgc = model.gc_to_rgc(bend.gc)
ry = rgc[begin + 4]
print("Ry", ry.item(), "rad")
torch.testing.assert_close(ry, bend.gc[0])

model.prepare()
model.apply(None, bend.accepted_condition)
residual = model.assemble_gc_force(bend.gc)
print("Residual norm", residual.norm().item())
```

`accepted_condition` 保存与 `gc` 对应的载荷，包括提前停止时已接受的中间载荷。`get_rgc()` 读取最近一次计算的缓冲区，指定工况的后处理从该结果的 `gc` 出发。

## 5. 压力导数和形状导数

`get_jacobian` 给出 GC 对载荷参数的偏导。这里恰好只有一个 GC 和一个标量压力，结果为 `[1,1]`。形状导数以原始节点坐标 `[4,3]` 为设计变量。分析器将定义副本交给回调，再用带计算图的参数构建 CPU 装配。

```python
analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
jac = analyzer.get_jacobian("bend", "pressure")["bend"]["pressure"]
nodes = controller.definition.get_part("final_model").parameters.nodes


def apply_design(definition, coordinates):
    definition.get_part("final_model").parameters = fe.PartParameters(coordinates)


def rotation(states):
    state = states["bend"]
    assembly = state.assembly
    offset, _ = assembly.get_rgc_slice("RP1")
    return assembly.gc_to_rgc(state.gc)[offset + 4]


gradient = analyzer.get_sensitivity("bend", nodes, apply_design, rotation)
print("dRy/dp", jac.item())
print("dRy/dX", gradient)
```

本算例在 CPU 上的参考结果为转角 `−0.00196026 rad`，压力导数 `−0.195973`，顶点 Z 坐标导数 `−0.00195885`。

`gradient[3, 2]` 表示只改变顶点初始 Z 坐标时，平衡转角的一阶变化率。参考点位置保持固定。设计点改变后，更新模型定义，重新初始化和求解，再创建对应的分析器。

## 6. 模型与结果重放

`.tfea` 同时保存装配定义与求解器，求解器记录求解选项、完整工况树和每个工况的载荷参数。回放单步响应时，使用 `.tfea` 和该步的 `.tres` 即可。结果文件包含该步的目标载荷、位移及状态。下面的代码也可在新的 Python 进程中独立运行。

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

同一流程的大网格示例见 [C++ 内核](../../example/kernel/pressure_test.cpp)、[C 接口](../../example/c/pressure_test.c)和 [Python](../../example/python/pressure_test.py)。它们使用实际受压结构的网格、参考点和加载路径。
