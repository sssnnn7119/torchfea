# INP 与 Controller 转换

INP 模块以 `5349e85294464e9f7ec3d916dbbf350d9cc3b957` 的四个入口为基础，适配当前的 Part、Assembly 和 Runtime 架构。`FeaInp` 的公共接口如下。

| 入口 | 职责 |
| --- | --- |
| `from_inp(path)` | 读取 INP 文档并保留原始记录 |
| `to_inp(path)` | 将文档写入 INP 文件 |
| `from_controller(controller, ...)` | 将模型、装配条件及已配置的静力工况导出为 INP 文档 |
| `to_controller(create_instance)` | 导入 Part、Assembly 及支持的装配条件，Solver 和工况由调用方配置 |

## 导入与求解

```cpp
#include "inp/inp.h"
#include "assembly/loads/pressure.h"

const auto deck = torchfea::inp::FeaInp::from_inp("example/models/C3D4.inp");
const auto controller = deck.to_controller();
const auto &loads = controller->get_definition().m_loads_def;
controller->get_solver().add_step({"pressure",
    {{loads.begin()->first, std::make_shared<torchfea::PressureParameters>(torch::tensor(.06, torch::kDouble))}},
    {}});
const auto result = controller->solve().front();
```

`to_controller()` 在 AssemblyDefinition 中按名称登记只读 PartDefinition 指针，并按 INP 的 Assembly 创建实例、参考点、耦合、边界和载荷定义。实例通过名称解析到对应的 Part 本体，参考运行数据在同一 Part 的实例之间共享。坐标和导入材料常数使用 CPU float64，Runtime 按指定设备准备计算数据。

Controller 自带默认 Solver。调用方用 `std::make_unique` 创建求解器，通过 `solver->add_step()` 配置工况及各载荷参数，再用 `set_solver(std::move(solver))` 将所有权交给 Controller。INP 中的 Solver 设置、步骤顺序、载荷幅值与幅值历程保留在文档中；模型转换提取各步骤中的载荷几何定义。当前曲线和工况值由调用方通过原生接口设置。完整流程见 [C3D4 算例](../example/kernel/pressure_test.cpp)。

`to_controller(false)` 仅导入 Part 注册表，便于调用方自行建立 Assembly。对于只包含 Part 的网格文件，默认调用为每个 Part 创建单位放置实例；对于显式 Assembly，使用文件中的实例和变换。

## 模型与装配映射

| INP 数据 | 内核表示 |
| --- | --- |
| `*Node` | Part 参考坐标；原始标签映射到零起始节点行号 |
| `*Element` | STL 连接关系；原 Abaqus 单元标签减一，保留稀疏编号 |
| `*Nset`、`*Elset` | 节点与单元集合；支持重复块、隐式集合、生成范围及嵌套引用 |
| `*Surface, type=ELEMENT` | 单元标签集合与零起始 Abaqus 面号，`S1` 对应 `0` |
| `*Solid Section` | 按材料区域划分单元块，每个块持有一个材料模型 |
| `*Instance` | 共享 Part、平移和轴角旋转转换得到的实例姿态 |
| Assembly 中的 `*Node` | 参考点，优先使用对应单节点集合的名称 |
| `*Coupling`、`*Kinematic` | 参考点与节点面或单元面的刚性耦合 |
| `*Boundary` | 节点或参考点的零位移分量 |
| `*Dsload`、压力形式的 `*Dload` | 实例曲面上的 PressureDefinition，目标幅值由 WorkCondition 提供 |

装配级选择转换为 Part 内的具名集合或曲面，装配条件通过实例引用这些选择。共享 Part 的不同实例保留各自的选择和放置关系。实体节点使用三个平移分量，参考点使用三个平移及三个旋转分量。当前边界布局在模型内固定。

## 材料与单元

单元支持 C3D4、C3D6、C3D8、C3D10、C3D15 和 C3D20，形函数、面节点顺序与积分规则沿用现有实现。材料支持 LinearElastic 和可压缩 NeoHookean。INP 的 `*Hyperelastic, neo hooke` 参数转换为：

\[
\mu = 2 C_{10}, \qquad \kappa = 2 / D_1.
\]

NeoHookeanRuntime 沿用原等容分解与体积能量形式，参数复制保留自动微分关系。材料分区通过源单元块表示，跨区域的面选择继续按单元标签解析。

## 导出与原文写回

```cpp
const auto job = torchfea::inp::FeaInp::from_controller(*controller);
job.to_inp("build/model.inp");
```

导出读取模型输入，写出参考网格、材料分区、实例姿态、参考点、边界与耦合，并将 Solver 中已配置的顺序工况写为静力分析步。增量控制通过 `from_controller()` 的参数指定。材料可按单元变化，每个单元内使用统一的积分点常数；同一目标曲面上的多个压力贡献合并输出。

未知关键字、注释、换行和符号数据由记录层保留，文件读写往返保持未修改记录的原始文本。超出当前内核能力的材料、载荷、约束或边界在模型转换时报告错误。模型与结果持久化继续由独立模块承担。
