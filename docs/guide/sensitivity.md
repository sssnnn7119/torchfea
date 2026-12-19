# 载荷 Jacobian 与设计灵敏度

[说明书目录](../README.md) · [整体流程](workflow.md) · [静力求解](solver.md) · [类与方法](../reference/solver.md) · [伴随方程](../design/sensitivity.md)

灵敏度模组默认开启。自定义构建时可用 `-DTORCHFEA_ENABLE_SENSITIVITY=OFF` 关闭，详见[构建选项](build.md)。Python 中可用 `torchfea.sensitivity.is_available()` 检查当前动态库。

载荷 Jacobian 表示平衡状态下独立广义位移对载荷参数的偏导数。形状灵敏度表示标量目标对初始节点坐标的总导数。目标函数可包含多个工况的平衡位移和载荷 Jacobian。

| 待求量                             | `StaticSensitivityAnalyzer` 方法                                          | 输出                                             |
| ---------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------ |
| `bend` 平衡位移对压力的导数        | `get_jacobian(steps, loads)`                                              | 两层映射 `[工况名][载荷名]`，每块形状为 `[n, q]` |
| `RP1` 转角对节点坐标的梯度         | `get_sensitivity(steps, design, apply_design, objective)`                 | 标量目标对设计张量的总导数                       |
| 压力响应矩阵平方和对节点坐标的梯度 | `get_jacobian_sensitivity(steps, loads, design, apply_design, objective)` | 含 Jacobian 贡献的标量目标总导数                 |

`n` 是 [GC](assembly.md) 的独立自由度数。`q` 是当前载荷参数展平后的长度。两个设计灵敏度方法都返回与 `design` 形状和浮点类型一致的 CPU 张量。三个入口的返回值都已脱离计算图。

## 输入工况与结果维度

本页 Python 示例接续[分支工况与并行求解](solver.md#分支工况与并行求解)，使用该节生成的 `controller` 和 `results`。分析器接收模型定义和一组结果，按工况名选择平衡解。静力求解可在 CUDA 上执行，求导统一使用 CPU。

```python
import torchfea as fe

analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
blocks = analyzer.get_jacobian("bend", "pressure")
dgc_dp = blocks["bend"]["pressure"]
print(dgc_dp.shape)
```

`steps` 和 `loads` 在 Python 中都接受单个名称或名称序列。C++ 传 `std::vector<std::string>`，例如 `analyzer.get_jacobian({"bend"}, {"pressure"})`。每次至少选择一个收敛工况，可跨分支。两组名称在各自列表内唯一。

**空载荷列表的含义取决于方法。** `get_jacobian("bend")` 返回该工况的全部载荷块。`get_jacobian_sensitivity("bend", [], ...)` 让目标回调只使用位移和模型数据，各状态的 `jacobian` 为空。

`dgc_dp[:, 0]` 表示所有独立广义坐标对压力标量的导数。三分量力矩的块有三列，列序与[载荷参数](loads.md)的 `m_values` 一致。行号遵循 GC 编号，提取物理参考点的位移或转动时应考虑约束和 [RGC 展开](assembly.md)。

只需要部分列时，可将 Python 的 `get_jacobian_sensitivity` 第二个参数写成按工况和载荷分组的字典。假设模型中有三分量力矩 `moment`，传入 `{"bend": {"moment": [2, 0]}}` 后，回调中的 `states["bend"].jacobian["moment"]` 只有两列，第 0 列对应原参数 2，第 1 列对应原参数 0。没有请求列的工况仍提供 `gc`，其 `jacobian` 为空。前向线性求解和反向求导都按选定的列执行。

C++ 调用同一方法时，将 `p_loads` 留空，在最后一个参数传入 `torchfea::JacobianColumns`。每个载荷的参数下标从零开始，必须互不重复。

## 参考点转角对初始节点坐标的梯度

设计变量取自 `PartDefinition.parameters.nodes`。`apply_design` 将同一组坐标接入本次分析的自动微分图，`objective` 读取对应的平衡状态。参考点在 RGC 中按三个位移、三个转动分量排列，零基偏移 4 是绕 Y 轴的转动分量。

```python
design = controller.definition.get_part("final_model").parameters.nodes


def apply_design(definition, nodes):
    definition.get_part("final_model").parameters = fe.PartParameters(nodes)


def rotation(states):
    state = states["bend"]
    assembly = state.apply()
    begin, _ = assembly.get_rgc_slice("RP1")
    return assembly.gc_to_rgc(state.gc)[begin + 4]


gradient = analyzer.get_sensitivity("bend", design, apply_design, rotation)
print(gradient.shape)
```

若输入节点坐标为 `[N, 3]`，`gradient[i, 2]` 给出转动分量对零基节点 `i` 初始 Z 坐标的导数，单位是弧度除以模型长度单位。[二次单元](part.md)由原网格升阶时，计算图会把中间节点的影响传回原始节点。给优化器的梯度仍与传入的 `design` 一一对应。

C++ 程序按[C++ 内核的链接规则](interfaces.md#c-内核)使用 CMake 目标 `torchfea_sensitivity`，包含 `sensitivity/sensitivity_analyzer.h`。以下代码使用同一模型定义和 `controller.solve()` 返回的结果。

```cpp
const auto &definition = controller.get_definition();
const torchfea::StaticSensitivityAnalyzer analyzer(definition, results);
const auto design = definition.get_parts().at("final_model")->m_parameters.m_nodes;
const auto gradient = analyzer.get_sensitivity(
    {"bend"}, design,
    [](torchfea::AssemblyDefinition &p_definition, const torch::Tensor &p_nodes)
    {
        p_definition.set_part_parameters("final_model", torchfea::PartParameters(p_nodes));
    },
    [](const auto &p_states)
    {
        const auto &state = p_states.at("bend");
        const auto &assembly = state.apply();
        const auto begin = assembly.get_rgc_slice("RP1").first;
        return assembly.gc_to_rgc(state.m_gc).select(0, begin + 4);
    });
```

### 回调与模型生命周期

[StaticSensitivityAnalyzer](../../modules/sensitivity/sensitivity_analyzer.h) 独立持有模型定义与结果。加入结果时校验 `model_hash`，按工况名索引。C++ 也可用 `add_result(result)` 逐步加入结果。原控制器可继续求解或释放。

一次设计灵敏度调用中，`apply_design` 执行一次，随后 `objective` 对全部所选工况共同执行一次。改变多个工况的权重或组合方式时，只需调整目标函数。

| 回调                               | 收到的对象                                     | 使用要点                                                                                                                       |
| ---------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `apply_design(definition, design)` | `AssemblyDefinition` 副本和可求导的 CPU 叶张量 | 将带计算图的参数写入定义，保留求解时的数值、类型和形状                                                                         |
| `objective(states)`                | 按工况名称查询的 `StaticSensitivityState` 映射 | 返回仅含一个浮点元素的 Tensor。普通灵敏度要求目标至少依赖一个所选工况的 `gc`。保持 Tensor 运算直到返回，`.item()` 会切断计算图 |

`StaticSensitivityState` 提供工况切换方法和两组独立张量。

| Python     | C++          | 含义                                                                     |
| ---------- | ------------ | ------------------------------------------------------------------------ |
| `apply()`  | `apply()`    | 在共享装配上施加该工况，返回只读视图。C++ 返回 `const Assembly &`        |
| `gc`       | `m_gc`       | 从已收敛结果复制的可求导独立位移，形状 `[n]`                             |
| `jacobian` | `m_jacobian` | 按载荷名查询的可求导矩阵。仅在 `get_jacobian_sensitivity` 指定载荷时填充 |

设计回调返回后，分析器核对定义哈希，再按 `create_component() → initialize() → prepare()` 构建一份 CPU 装配。所有工况复用这份装配及其载荷组件和 RGC 工作区。每次切换工况，`apply(nullptr, result.m_work_condition, 1.)` 恢复对应的载荷。各工况的 GC 和 Jacobian 独立保存。

**查询载荷时，先取完当前工况的值，再切换工况。** 调用 `assembly = states["preload"].apply()` 后，通过 `assembly.get_load("pressure").get_parameter_values()` 取得压力张量。`states["bend"].apply()` 将共享装配切换到弯曲工况。再次调用 `states["preload"].apply()` 即可恢复预载。装配和子组件视图仅在目标回调期间有效。

设计张量可以是坐标、材料参数或映射到多个组件的变量。分析器通过 `design.detach().cpu().clone()` 创建叶张量并开启梯度记录。更新设计点时，将新数值写入控制器的定义，重新初始化、求解，再用新定义和结果创建分析器。

### 基于模型与结果存档的灵敏度分析

[完整算例](workflow.md)生成的模型文件和 `bend` 工况结果可用于独立进程中的灵敏度分析。以下代码使用本节定义的 `apply_design` 和 `rotation` 回调。

```python
from pathlib import Path

folder = Path("build/example/manual")
definition = fe.load_model(folder / "tetra.tfea", devices="cpu").definition
saved = fe.StaticResult.load(folder / "bend.tres")
assert saved.converged and saved.model_hash == definition.get_model_hash()
offline = fe.StaticSensitivityAnalyzer(definition, [saved])
nodes = definition.get_part("final_model").parameters.nodes
saved_gradient = offline.get_sensitivity("bend", nodes, apply_design, rotation)
```

## 多工况压力响应差的形状灵敏度

目标函数为 `bend` 和 `preload` 两个平衡点的压力 Jacobian 之差的 Frobenius 范数平方。各工况的 `jacobian["pressure"]` 分别在对应的平衡点计算。

```python
def response_change(states):
    low = states["preload"].jacobian["pressure"]
    high = states["bend"].jacobian["pressure"]
    return (high - low).square().sum()


response_gradient = analyzer.get_jacobian_sensitivity(
    ["preload", "bend"], ["pressure"], design, apply_design, response_change
)
```

该目标衡量两个平衡点的压力响应差异。若希望只衡量 `bend` 的响应，把目标改为 `states["bend"].jacobian["pressure"].square().sum()` 并只请求 `"bend"`。GC 同时包含平移和转动时，可先选取所需分量或根据物理单位设置权重。

使用 `get_jacobian_sensitivity` 时，从回调参数读取 Jacobian 才能得到它对设计变量的贡献。预先在外部调用 `get_jacobian()` 得到的是数值快照，适合读取响应或独立校验。

### C++ 联合位移与载荷响应

沿用前文 C++ 算例的 `analyzer` 和 `design`。目标取两步 GC 差的平方和与末步压力 Jacobian 的平方范数之和。工程应用可按参考位移和压力尺度对两项分别归一化。

```cpp
const auto joint_gradient = analyzer.get_jacobian_sensitivity(
    {"preload", "bend"}, {"pressure"}, design,
    [](torchfea::AssemblyDefinition &p_definition, const torch::Tensor &p_nodes)
    {
        p_definition.set_part_parameters("final_model", torchfea::PartParameters(p_nodes));
    },
    [](const auto &p_states)
    {
        const auto &preload = p_states.at("preload");
        const auto &bend = p_states.at("bend");
        return (bend.m_gc - preload.m_gc).square().sum()
             + bend.m_jacobian.at("pressure").square().sum();
    });
```

## 两工况转角增量对节点坐标和材料参数的导数

[Python](../../example/python/pressure_test.py)、[C++](../../example/kernel/pressure_test.cpp) 和 [C](../../example/c/pressure_test.c) 三个版本的软体执行器算例从 [INP 网格](../../example/models/pressure_c3d4.inp)导入零件 `final_model`。第一条加载路径包含预压工况 `route_1_0.04kPa` 和后续工况 `route_1_0.06kPa`。两步均收敛后，将两个结果传给同一个 `StaticSensitivityAnalyzer`，在一次 `get_sensitivity()` 调用中指定这两个工况。

**设计向量。** 将初始坐标 `nodes.reshape(-1)` 与 `C3D4` 单元块中 `material_0` 的两个 `NeoHookean` 标量参数依次拼接。20,723 个节点对应 62,169 个坐标分量，设计向量共 62,171 个分量。`apply_design` 按下表拆分设计向量，将各分量写入临时定义，保留计算图。

| 设计向量切片                 | 物理量                | 梯度分量                          |
| ---------------------------- | --------------------- | --------------------------------- |
| `design[:-2].reshape(-1, 3)` | 节点初始 X、Y、Z 坐标 | `gradient[:-2].reshape_as(nodes)` |
| `design[-2]`                 | 初始剪切模量 `mu`     | `gradient[-2]`                    |
| `design[-1]`                 | 体积模量 `kappa`      | `gradient[-1]`                    |

**两工况目标。** 目标回调对每个工况调用 `state.apply()`，通过 `gc_to_rgc(state.gc)` 恢复完整广义位移。`Ry(p)` 表示压力为 `p` 时参考点 `RP1` 绕 Y 轴的平衡转角，对应参考点区间的零基偏移 4。目标为 `J = Ry(0.06 kPa) − Ry(0.04 kPa)`，单位为弧度。目标梯度等于末步与预压步的平衡转角对同一设计向量的梯度之差。

| 文件                                     | 内容                                                                                                   |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `pressure_preload.tres`、`pressure.tres` | 预压和末步的平衡解，分别对应 0.04 kPa 和 0.06 kPa                                                      |
| `pressure_displacements.csv`             | 末步的节点位移                                                                                         |
| `pressure_sensitivity.csv`               | 节点坐标梯度，形状为 `[20723, 3]`，对应 `dJ_dx`、`dJ_dy`、`dJ_dz` 三列                                 |
| `pressure_material_sensitivity.csv`      | 零件、单元块、材料名称、参数值和两个标量导数，表头为 `part,element,material,mu,kappa,dJ_dmu,dJ_dkappa` |

使用随附网格和 CPU 求解时，参考值为 `J ≈ 0.49740664 rad`、`dJ/dmu ≈ −0.66559199`、`dJ/dkappa ≈ −0.01628991`。工况树决定加载顺序，传给分析器的工况名决定参与目标求值的平衡点。各工况梯度的累加公式见[多工况标量目标](../design/sensitivity.md#多工况标量目标)。

## 中心差分校验

对例一中的 `gradient`，取与 `design` 同形的方向 `v`，比较 `(gradient * v).sum()` 和 `(L(x + h v) - L(x - h v)) / (2h)`。以下片段为两侧各建一个控制器，原模型仍保留基准平衡解。它适用于本章示例中材料和放置都取自定义、只改变源节点坐标的情形。

```python
from copy import deepcopy

import torch


def evaluate(nodes):
    definition = deepcopy(controller.definition)
    apply_design(definition, nodes)
    trial = fe.FEAController(definition, controller.solver.options)
    for name in controller.solver.get_step_names():
        trial.solver.add_step(
            controller.solver.get_step(name), parent=controller.solver.get_parent(name)
        )
    model = trial.initialize()
    trial.solve()
    result = trial.solver.get_result("bend")
    assert result.converged
    begin, _ = model.get_rgc_slice("RP1")
    return model.gc_to_rgc(result.gc)[begin + 4]


v = torch.zeros_like(design)
v[-1, 2] = 1.0
h = 1e-5
reference = (evaluate(design + h * v) - evaluate(design - h * v)) / (2 * h)
print((gradient * v).sum().item(), reference.item())
```

对本章单位四面体，方向 `v` 只改变顶点的初始 Z 坐标，伴随法和中心差分的结果均约为 `-0.00195885`。比较时保证两侧都收敛到同一平衡分支，并结合模型尺度试几个步长。若加载路径跨过接触切换或失稳点，左右变化率可能出现跳变。

[几何梯度与异常隔离测试](../../tests/python/test_bindings.py)和[多载荷列的差分测试](../../tests/python/test_contributions.py)给出了可重现的数值校验。
