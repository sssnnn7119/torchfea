# 模型存档与结果回放

[说明书目录](../README.md) · [完整算例](workflow.md) · [静力求解](solver.md) · [存档格式](../design/archive.md) · [类与方法](../reference/archive.md)

| 文件         | 写入                          | 读取                               | 用途                                                         |
| ------------ | ----------------------------- | ---------------------------------- | ------------------------------------------------------------ |
| 模型 `.tfea` | `controller.save_model(path)` | `fe.load_model(path, devices=...)` | 恢复装配定义、求解选项和完整工况树                           |
| 结果 `.tres` | `result.save(path)`           | `fe.StaticResult.load(path)`       | 恢复一个收敛工况的目标载荷、平衡位移、执行设备和线性求解后端 |

模型转换见 [Abaqus INP 导入与导出](inp.md)和[旧版 NPZ 模型转换](compat.md)。

## 模型与结果配对

`model_hash` 标识装配定义。节点坐标、连接表、材料、实例放置、约束、边界和载荷定义共同确定该值。以压力为例，受压实例和曲面属于模型，目标压力值属于工况。调整压力值、求解选项、根工况初值或工作设备时，模型哈希保持相同。

-   **结果回放与灵敏度分析**要求结果和装配定义的哈希一致。用 `result.work_condition` 取得本次平衡解对应的实际载荷。相同工况名在不同求解中可以对应不同的目标值。
-   **热启动**只使用 `result.gc` 作为初始位移，允许模型哈希不同。跨模型复用时，需确认自由度数量、编号顺序及物理含义一致。在求解前调用 [`controller.solver.set_initial_guess({"preload": result.gc})`](solver.md#根工况初值与子工况继承)，或在[命令行](cli.md)指定 `--initial-guess preload FILE`。

## 平衡状态的加载与恢复

以下代码读取[完整算例](workflow.md)生成的文件。`load_model()` 默认使用存档中的工作设备，`devices="cpu"` 可覆盖原设备列表。`initialize()` 建立组件、分配自由度，随后可通过 `gc_to_rgc()` 还原参考点转角。计算残差时，先准备几何，再施加结果中的完整目标载荷。

```python
from pathlib import Path

import torchfea as fe

folder = Path("build/example/manual")
controller = fe.load_model(folder / "tetra.tfea", devices="cpu")
result = fe.StaticResult.load(folder / "bend.tres")
assert result.model_hash == controller.definition.get_model_hash()

assembly = controller.initialize()
gc = result.gc
assert gc is not None and gc.numel() == assembly.get_num_gc_dofs()
start, _ = assembly.get_rgc_slice("RP1")
ry = assembly.gc_to_rgc(gc)[start + 4]

assembly.prepare()
assembly.apply(None, result.work_condition)
residual = assembly.assemble_gc_force(gc)
print(result.name, ry.item(), residual.norm().item())
```

加载后的 `gc` 是一维 CPU 双精度张量。`result.execution_device` 记录原求解设备。父工况仅在增量求解时提供加载起点，恢复平衡状态可直接使用当前工况。利用已保存的模型定义与平衡位移计算梯度，见[离线灵敏度分析](sensitivity.md#基于模型与结果存档的灵敏度分析)。

## 修改模型后保存结果

`save_model()` 写入控制器当前可编辑的定义。求解器记录本次实际使用的装配快照的哈希。修改节点坐标、材料参数或实例放置后，重新初始化并求解，再保存相互匹配的模型与结果。

```python
part = controller.definition.get_part("final_model")
nodes = part.parameters.nodes.clone()
nodes[1, 0] = 1.01
part.parameters = fe.PartParameters(nodes)
assembly = controller.initialize()
controller.solve()
bend = controller.solver.get_result("bend")
if bend.converged:
    assert bend.model_hash == controller.definition.get_model_hash()
    controller.save_model(folder / "current-design.tfea")
    bend.save(folder / "current-design-bend.tres")
```

程序接口写入成功时会覆盖同路径的旧存档。未收敛或跳过的工况调用 `result.save()` 时，已有文件保持原样。批量求解时可按设计版本设置独立输出目录，以本次的 `result.converged` 判断结果是否可用。

`.tfea` 保存升阶前的输入网格和阶次。下次初始化时重新生成升阶节点，`prepare()` 重建计算缓存。根工况初值只在当前求解器的内存中保存，读档后可重新配置。
