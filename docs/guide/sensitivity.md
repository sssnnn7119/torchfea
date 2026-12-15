# 载荷 Jacobian 与设计灵敏度

[说明书目录](../README.md) · [整体流程](workflow.md) · [静力求解](solver.md) · [类与方法](../reference/solver.md)

压力导数衡量结构对载荷的响应。节点坐标导数衡量初始形状对平衡位移或压力响应的影响。

| 待求量                             | `StaticSensitivityAnalyzer` 方法                                          | 输出                                             |
| ---------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------ |
| `bend` 平衡位移对压力的导数        | `get_jacobian(steps, loads)`                                              | 两层映射 `[工况名][载荷名]`，每块形状为 `[n, q]` |
| `RP1` 转角对节点坐标的梯度         | `get_sensitivity(steps, design, apply_design, objective)`                 | 标量目标对设计张量的总导数                       |
| 压力响应矩阵平方和对节点坐标的梯度 | `get_jacobian_sensitivity(steps, loads, design, apply_design, objective)` | 含 Jacobian 贡献的标量目标总导数                 |

`n` 是 [GC](assembly.md) 的独立自由度数。`q` 是当前载荷参数展平后的长度。两个设计灵敏度方法都返回与 `design` 形状和浮点类型一致的 CPU 张量。三个入口的返回值都已脱离计算图。

## 输入工况与结果维度

沿用[静力求解](solver.md)中的 `controller` 和 `results`。分析器接收模型定义和一组结果，按工况名选择平衡解。静力求解可在 CUDA 上执行，求导统一使用 CPU。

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

## 例一　参考点转角对原始节点坐标的梯度

设计变量取自 `PartDefinition.parameters.nodes`。`apply_design` 将同一组坐标接入本次分析的自动微分图，`objective` 读取对应的平衡状态。参考点在 RGC 中按三个位移、三个转动分量排列，零基偏移 4 是绕 Y 轴的转动分量。

```python
design = controller.definition.get_part("final_model").parameters.nodes


def apply_design(definition, nodes):
    definition.get_part("final_model").parameters = fe.PartParameters(nodes)


def rotation(states):
    state = states["bend"]
    assembly = state.assembly
    begin, _ = assembly.get_rgc_slice("RP1")
    return assembly.gc_to_rgc(state.gc)[begin + 4]


gradient = analyzer.get_sensitivity("bend", design, apply_design, rotation)
print(gradient.shape)
```

若输入节点坐标为 `[N, 3]`，`gradient[i, 2]` 给出转动分量对零基节点 `i` 初始 Z 坐标的导数，单位是弧度除以模型长度单位。[二次单元](part.md)由原网格升阶时，计算图会把中间节点的影响传回原始节点。给优化器的梯度仍与传入的 `design` 一一对应。

C++ 程序链接 `torchfea_sensitivity`，包含 `sensitivity/sensitivity_analyzer.h`。以下代码使用同一模型定义和 `controller.solve()` 返回的结果。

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
        const auto &assembly = state.get_assembly();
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

`StaticSensitivityState` 记录一次回调所需的三项数据。

| Python     | C++              | 含义                                                                     |
| ---------- | ---------------- | ------------------------------------------------------------------------ |
| `assembly` | `get_assembly()` | 在共享装配上施加该工况，返回只读视图。C++ 返回 `const Assembly &`        |
| `gc`       | `m_gc`           | 从已收敛结果复制的可求导独立位移，形状 `[n]`                             |
| `jacobian` | `m_jacobian`     | 按载荷名查询的可求导矩阵。仅在 `get_jacobian_sensitivity` 指定载荷时填充 |

设计回调返回后，分析器核对定义哈希，再按 `create_component() → initialize() → prepare()` 构建一份 CPU 装配。所有工况复用这份装配及其载荷组件和 RGC 工作区。每次切换工况，`apply(nullptr, result.m_work_condition, 1.)` 恢复对应的载荷。各工况的 GC 和 Jacobian 独立保存。

**查询载荷时，先取完当前工况的值，再切换工况。** 例如，访问 `states["preload"].assembly` 后，调用 `get_load("pressure").get_parameter_values()` 取得压力张量。访问 `states["bend"].assembly` 时，共享装配上的载荷随之切换。再次访问 `states["preload"].assembly` 即可恢复预载。装配和子组件视图仅在目标回调期间有效。

设计张量可以是坐标、材料参数或映射到多个组件的变量。分析器通过 `design.detach().cpu().clone()` 创建叶张量并开启梯度记录。更新设计点时，将新数值写入控制器的定义，重新初始化、求解，再用新定义和结果创建分析器。

### 从存档独立求导

[完整算例](workflow.md) 保存了模型和 `bend` 的结果。沿用上面的 `apply_design` 和 `rotation`，可在另一个进程中直接计算该步梯度。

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

## 例二　多个工况的载荷响应对形状的梯度

下面把预加载和弯曲两个工况的压力响应组成一个目标。每个状态中的 `jacobian["pressure"]` 对应各自的平衡点，可以直接组合。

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

## 从平衡方程到梯度

记平衡位移为 `u = gc`，设计变量为 `x`，载荷展平参数为 `p`。在已收敛工况上，组装残差满足 `R(u, x, p) = 0`，切线刚度为 `K = ∂R/∂u`。三种求导均复用平衡位移和目标工况。

### 载荷响应矩阵

1. `_get_results()` 检查名称、结果和收敛状态。`get_jacobian()` 准备一份 CPU 装配，逐工况用 `apply(nullptr, work_condition, 1)` 恢复目标载荷，再用 `factorize_stiffness_matrix()` 对当前平衡点刚度执行 [CPU 直接分解](solver.md)。
2. `compute_jacobian()` 在同一装配上调用 `enable_load_gradients()`，使选定载荷的 `m_values` 成为独立可微张量。`jvp()` 对残差做方向导数，每次沿一个载荷参数的单位方向取列，拼出 `∂R/∂p`。
3. 复用当前工况的刚度分解，把多个参数列合并为一组右端，求解 `K J = -∂R/∂p`，再按载荷名拆分 `J = ∂u/∂p`。

### 普通伴随灵敏度

`get_sensitivity()` 先调用一次 `apply_design()`，构建可微装配。分析器在 `NoGradGuard` 下逐工况分解平衡点刚度。目标 `L` 第一次反向传播得到直接设计项和每个工况的位移偏导。对于目标涉及的每个工况，分析器依次执行两步。

1. 用该工况的分解求解 `K W = -∂L/∂u`。
2. 调用 `apply()` 恢复该工况，组装可微残差，将 `W·R` 对设计变量的导数累加到直接设计项。

因此一次目标计算就能汇总所有工况的梯度。仅在加载路径上作为父节点的工况帮助求得子节点的平衡解。若目标还需要父节点本身的响应，应在 `steps` 中同时选中它。

### 包含 Jacobian 的伴随灵敏度

`get_jacobian_sensitivity()` 先绑定设计图，再逐工况分解刚度，用同一工况的分解计算 `J` 和后续伴随向量。目标第一次反向传播同时给出对设计、位移和 Jacobian 各列的偏导。分析器依次调用 `apply()` 恢复各工况，计算对应的梯度贡献。

-   位移项使用 `W0 = -K⁻¹(∂L/∂u)`。对于每个有贡献的载荷参数列 `j`，求解 `K W1 = ∂L/∂J[:, j]`。
-   在当前点用 `u + J[:, j] × (p[j] - p[j].detach())` 组装系统。括号中的数值为零，求导时会带入平衡位移沿该载荷方向的变化，因此可以同时求得刚度和残差随载荷变化的项。
-   内核累加各列对伴随方程的修正与残差贡献，再对设计图反向传播。某列的目标梯度绝对值之和小于 `1e-8` 时跳过该列。累计刚度修正向量的绝对值之和大于 `1e-8` 时才额外求解一次。

详细计算见[分析器实现](../../modules/sensitivity/sensitivity_analyzer.cpp)。Python 的回调封装和异常传递见[分析器包装](../../python/torchfea/sensitivity.py)。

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
