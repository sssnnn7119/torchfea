# INP 与 Part、Controller 转换

`FeaInp` 的公共接口如下。

| 入口                               | 职责                                                                   |
| ---------------------------------- | ---------------------------------------------------------------------- |
| `from_inp(path)`                   | 读取 INP 文档并保留原始记录                                            |
| `to_inp(path)`                     | 将文档写入 INP 文件                                                    |
| `from_controller(controller, ...)` | 将模型、装配条件及已配置的静力工况导出为 INP 文档                      |
| `to_part(name)`                    | 按名称导入一个可编辑的 PartDefinition，供调用方构造 AssemblyDefinition |
| `to_controller(create_instance)`   | 导入 Part、Assembly 及支持的装配条件，Solver 和工况由调用方配置        |

## 按名称导入单个零件

```cpp
const auto deck = torchfea::inp::FeaInp::from_inp("example/models/pressure_c3d4.inp");
const auto part = deck.to_part("final_model");
torchfea::AssemblyDefinition assembly;
assembly.add_part(part, "final_model");
assembly.add_instance(torchfea::InstanceDefinition("final_model"), "final_model-1");
```

`to_part` 精确匹配 `*Part` 名称，返回独立的 `torchfea::PartDefinition`。零件保留节点、单元、材料分区、节点集和零件内的单元面。材料从文档的 `*Material` 记录解析。装配级集合、实例变换、载荷和边界由调用方另行定义。找不到名称时抛出 `std::out_of_range`。完整示例见 [C++ 压力算例](../../example/kernel/pressure_test.cpp)。

## 导入整个模型与求解

```cpp
#include "inp/inp.h"
#include "assembly/loads/pressure.h"

const auto deck = torchfea::inp::FeaInp::from_inp("example/models/pressure_c3d4.inp");
const auto controller = deck.to_controller();
const auto &loads = controller->get_definition().get_loads();
controller->get_solver().add_step({"pressure",
    {{loads.begin()->first, std::make_shared<torchfea::PressureParameters>(torch::tensor(.06, torch::kDouble))}}});
const auto result = controller->solve().front();
```

`to_controller()` 在 AssemblyDefinition 中按名称登记只读 PartDefinition 指针，并按 INP 的 Assembly 创建实例、参考点、耦合、边界和载荷定义。实例通过名称解析到对应的 Part 本体，同一 Part 的实例共享参考几何。坐标和导入材料常数使用 CPU float64，求解时将准备好的张量迁移到工作线程指定的设备。

Controller 自带默认 Solver。调用方可直接通过 `get_solver().add_step()` 配置工况及各载荷参数。INP 中的 Solver 设置、步骤顺序、载荷幅值与幅值历程保留在文档中；模型转换提取各步骤中的载荷几何定义。当前曲线和工况值由调用方通过原生接口设置。完整流程见 [C3D4 算例](../../example/kernel/pressure_test.cpp)。

`to_controller(false)` 仅导入 Part 注册表，便于调用方自行建立 Assembly。对于只包含 Part 的网格文件，默认调用为每个 Part 创建单位放置实例；对于显式 Assembly，使用文件中的实例和变换。

## 模型与装配映射

| INP 数据                       | 内核表示                                                                   |
| ------------------------------ | -------------------------------------------------------------------------- |
| `*Node`                        | Part 参考坐标；原始标签映射到零起始节点行号                                |
| `*Element`                     | 导入时将原始单元标签映射为块名和零起始行号                                 |
| `*Nset`、`*Elset`              | 节点集保存在 Part，单元集仅在 INP 内解析材料分区、曲面和载荷，支持嵌套引用 |
| `*Surface, type=ELEMENT`       | 块名、局部行号列表和零起始面号，`S1` 对应 `0`                              |
| `*Solid Section`               | 按材料区域划分单元块，每个块持有一个材料模型                               |
| `*Instance`                    | 共享 Part、平移和轴角旋转转换得到的实例姿态                                |
| Assembly 中的 `*Node`          | 参考点，优先使用对应单节点集合的名称                                       |
| `*Coupling`、`*Kinematic`      | 参考点与节点面或单元面的刚性耦合                                           |
| `*Boundary`                    | 节点或参考点的零位移分量                                                   |
| `*Cload`                       | 装配参考点的 1–3 分量映射为 `ConcentrateForce`，4–6 分量映射为 `Moment`    |
| `*Dload` 的 `BX`、`BY`、`BZ`   | 按实例和完整单元块映射为 `BodyForce`，每个分量的选择均需覆盖完整单元块     |
| `*Dsload`、压力形式的 `*Dload` | 实例曲面上的 PressureDefinition，目标幅值由 WorkCondition 提供             |

装配级选择转换为 Part 内的具名集合或曲面，装配条件通过实例引用这些选择。共享 Part 的不同实例保留各自的选择和放置关系。实体节点使用三个平移分量，参考点使用三个平移及三个旋转分量。当前边界布局在模型内固定。

## 材料与单元

支持 C3D4、C3D6、C3D8、C3D10、C3D15 和 C3D20。压力或接触引用 `part_extern` 时，导出器会写入对应的单元集和曲面。导入时会检查同名曲面是否恰好覆盖全部只出现一次的面，随后由 Part 在构建时重新生成。

| TorchFEA 材料                     | INP 材料卡和参数                                                            |
| --------------------------------- | --------------------------------------------------------------------------- |
| LinearElastic                     | `*ELASTIC`，E、ν                                                            |
| NeoHookean                        | `NEO HOOKE`，C10 = μ/2、D1。也接受一阶 `REDUCED POLYNOMIAL`                 |
| MooneyRivlin                      | `MOONEY-RIVLIN`，C10、C01、D1。也接受一阶 `POLYNOMIAL`                      |
| Yeoh                              | `YEOH`，C10、C20、C30、D1 至 D3。也接受三阶 `REDUCED POLYNOMIAL`            |
| Ogden                             | `OGDEN, N=n`，按项交替排列 μ、α，后接 D1 至 Dn。支持 1 至 6 项，α 不能为零  |
| ArrudaBoyce                       | 默认写为五阶 `REDUCED POLYNOMIAL`，仅当系数与八链展开式一致时才按该模型导入 |
| ArrudaBoyce，`abaqus_volume=True` | `ARRUDA-BOYCE`，μ、√N、D                                                    |
| NeoHookeanLnJ                     | `USER, TYPE=COMPRESSIBLE, PROPERTIES=2`，μ、κ                               |
| Gent                              | `USER, TYPE=COMPRESSIBLE, PROPERTIES=3`，μ、Jm、κ                           |

表中超弹性模型均使用 [\*HYPERELASTIC](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-hyperelastic.htm)。内置可压缩模型取 D1 或 D = 2/κ，其余体积系数为零。默认 ArrudaBoyce 的体积能为 `κ (J−1)² / 2`，五阶多项式保留这个形式。直接导入 Abaqus 八链模型会启用 `abaqus_volume`，按其[能量定义](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEMATRefMap/simamat-c-hyperelastic.htm)使用 `κ ((J²−1)/2 − ln J) / 2`。`.tfea` 一并保存该选项。

两种 USER 模型通过材料名前缀 `TF_NeoHookeanLnJ_` 和 `TF_Gent_` 识别。TorchFEA 自身可直接读写这两种材料。在 Abaqus/Standard 中运行时，请将 [UHYPER 子程序](../../example/abaqus/torchfea_uhyper.for) 放到作业目录，执行 `abaqus job=model user=torchfea_uhyper.for`。其他用户自定义材料无法自动推断本构关系。

## 导出与原文写回

```cpp
const auto job = torchfea::inp::FeaInp::from_controller(*controller);
job.to_inp("build/model.inp");
```

从 Controller 导出时，每个 Part 内的所有单元块共用从 1 开始的连续编号。曲面、材料分区和载荷使用同一编号映射。导入后再导出可能改变原始标签和块名。互不重叠的材料分区会生成相应的 `*Elset` 和 `*Solid Section`。同一行上叠加多种材料时，导出会报错，请使用 `.tfea` 保存完整定义。

导出读取模型输入，写出参考网格、材料分区、实例姿态、参考点、边界与耦合，并将 Solver 中已配置的顺序工况写为静力分析步。增量控制通过 `from_controller()` 的参数指定。材料可按单元变化，每个单元内使用统一的积分点常数；同一目标曲面上的多个压力贡献合并输出。参考点载荷按点及分量合并，体力按实例、单元标签和方向合并。

未知关键字、注释、换行和符号数据由记录层保留，文件读写往返保持未修改记录的原始文本。超出当前内核能力的材料、载荷、约束或边界在模型转换时报告错误。模型与结果持久化继续由独立模块承担。

## 弹簧、罚载荷、关节与接触

弹簧、罚载荷和接触默认可以导出。将罚关节换成理想连接器会改变模型刚度，因此带关节的模型需要显式开启最后一个参数 `p_native_interactions`。

```cpp
const auto job = torchfea::inp::FeaInp::from_controller(
    *controller, true, .1, 1e-6, .1, 1000, /*p_native_interactions=*/true);
job.to_inp("build/interactions.inp");
```

| TorchFEA 定义                 | Abaqus 表达                                                         | 转换规则                                                                                                      |
| ----------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `SpringRpRp`、`SpringRpPoint` | `SPRINGA`                                                           | 两端初始距离须大于零且无预拉伸或预压缩。固定端由辅助节点和三个平移约束表示                                    |
| `PenaltyDof`                  | `SPRING1` 和 `*Cload`                                               | 对参考点或未被耦合的实例节点施加刚度 `k`，每步叠加 `k * target`。有限转动下，转动弹簧与旋转向量罚能可能有差异 |
| `SphericalJoint`              | `CONN3D2` 和 `JOIN`                                                 | 连接点偏离参考点时，通过 `*MPC` 的 `BEAM` 约束传递运动                                                        |
| `SingleDoFJoint`              | `CONN3D2` 和 `HINGE` 或 `TRANSLATOR`                                | 按纯转动或纯平移选择连接器，局部第一轴沿自由方向。零向量和混合螺旋方向不支持                                  |
| `Contact`、`ContactSelf`      | `*Contact`、`*Contact Inclusions` 和 `*Contact Property Assignment` | 使用无摩擦硬接触。反向重复面对合并，自接触使用同一曲面作为两端                                                |

跨分析步共用同一组连接单元。弹簧和罚载荷刚度必须为正且保持不变，固定端位置、关节连接点与自由轴也须保持不变。关节的有限罚刚度、接触罚参数和初始自接触排除规则不会传给 Abaqus，文件中会写入相应注释。

`to_controller()` 可读回上述装配级连接和显式接触对的定义。它把导出时生成的固定端、偏置锚点还原到对应载荷中，不额外创建用户参考点。同一自由度上的 `SPRING1` 和 `*Cload` 视作一个罚载荷，无法从合力分离原来的独立外力。其他直接作用在实体节点上的 `*Cload` 仍不支持。

读回后需要按导入的载荷名称重新配置 `WorkCondition`，包括弹簧刚度与固定端位置、关节连接点与自由方向、接触参数等。要保留完整工况和原始罚模型，请使用 TorchFEA 原生存档。混合模型与纯参考点两步求解见 [载荷测试](../../tests/cpp/test_loads.cpp)。
