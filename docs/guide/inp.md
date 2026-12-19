# Abaqus INP 导入与导出

[说明书目录](../README.md) · [零件与单元](part.md) · [模型存档](io.md) · [INP 类与方法](../reference/inp.md)

[`torchfea::inp::FeaInp`](../../src/include/inp/inp.h) 按源文件顺序保存记录，Python 的 [`fe.FeaInp`](../../python/torchfea/inp.py) 通过句柄持有同一类文档。

| 入口                                       | 产生的对象与用途                                                                                                           |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `FeaInp.from_inp(path)`                    | 读取文件为记录树，保留原文及额外关键字，适合继续转换或原文写回                                                             |
| `deck.to_inp(path)`                        | 把现有文档写到目标路径。对保持原样的记录复用原文和换行，写入时会覆盖目标文件                                               |
| `deck.to_part(name)`                       | 按 `*Part` 精确名称取独立的 `PartDefinition`，保留网格、材料、节点集和零件内的单元面。实例放置和装配条件可由调用方重新定义 |
| `deck.to_controller(create_instance=True)` | 导入零件以及支持的装配条件。C++ 返回 `unique_ptr<FEAController>`。传 `False` 只登记零件                                    |
| `FeaInp.from_controller(controller, ...)`  | 按模型的参考构型和已注册的顺序工况生成新的 Abaqus 作业文档，再用 `to_inp()` 写文件                                         |

`fe.from_inp(path_or_deck, create_instance=True)` 是 Python 的便捷入口，会直接返回控制器。`fe.FeaInp.from_inp(path)` 返回文档，适合只提取一个零件或保留原文及额外关键字。

## 按名称导入单个零件

[压力算例](../../example/python/pressure_test.py)提取 `final_model` 的参考网格和材料，再单独定义实例、参考点、耦合、边界与压力。对应的 C++ 调用见[内核算例](../../example/kernel/pressure_test.cpp)。

```python
import torchfea as fe

part = fe.FeaInp.from_inp("example/models/pressure_c3d4.inp").to_part("final_model")
assembly = fe.AssemblyDefinition()
assembly.add_part(part, "final_model")
assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model-1")
```

`to_part(name)` 按 `*Part` 名称精确匹配，从文档中的 `*Material` 记录解析材料。名称缺失时，Python 抛出 `KeyError`，C++ 抛出 `std::out_of_range`。

## 导入整个模型与求解

`to_controller()` 将零件、实例、参考点、耦合、边界和载荷选区转换为装配定义。纯零件网格默认给每个零件创建同名的单位放置实例，显式装配沿用文档中的实例变换。节点坐标和材料常数按 CPU 双精度存储。

导入后的控制器使用默认静力求解器，工况树为空。原文件 `*Step` 的求解控制、载荷幅值和时间历程保留在文档层。以下模型仅含一种压力载荷，求解时按导入后的载荷名注册目标值。多个载荷并存时，先按 `controller.definition.loads.items()` 核对名称与类型，再为每个工况配置完整参数。

```python
import torchfea as fe

controller = fe.from_inp("example/models/pressure_c3d4.inp")
controller.solver = fe.solver.StaticImplicitSolver(tolerance=1e-8, worker_devices=["cpu"])
(load,) = controller.definition.loads
controller.solver.add_step(fe.WorkCondition("pressure", {load: fe.loads.PressureParameters(0.06)}))

result = controller.solve()[0]
gc = result.gc
if result.converged and gc is not None:
    assembly = controller.assembly
    start, end = assembly.get_rgc_slice("final_model-1")
    displacement = assembly.gc_to_rgc(gc)[start:end].reshape(-1, 3)
    assembly.prepare()
    assembly.apply(None, result.work_condition)
    force = assembly.assemble_rgc_force(gc)[start:end].reshape(-1, 3)
```

随附的压力模型含有 20,723 个节点。该示例返回的位移和节点力均为 `[20723, 3]` 的张量。C++ 使用 `deck.to_controller()` 获取控制器，再通过 `get_solver().add_step()` 添加工况。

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

## 导出与原文写回

**原文写回。** `FeaInp.from_inp(path)` 与 `deck.to_inp(path)` 直接经过记录层。记录内容保持原样时，原始关键字、额外选项、注释、换行和符号数据一并保留。材料、载荷、约束或边界的支持范围在模型转换阶段检查。

**作业导出。** `FeaInp.from_controller()` 使用参考网格、材料分区、实例姿态、参考点、边界和耦合生成新的作业文档。以下示例使用[完整算例](workflow.md)保存的模型。导出后重新读取网格与控制器，并为导入的压力定义配置目标值。

```python
from pathlib import Path

import torchfea as fe

folder = Path("build/example/manual")
controller = fe.load_model(folder / "tetra.tfea", devices="cpu")
job = fe.FeaInp.from_controller(controller, nlgeom=True, initial_increment=0.1)
job.to_inp(folder / "tetra.inp")

deck = fe.FeaInp.from_inp(folder / "tetra.inp")
part = deck.to_part("final_model")
assert part.parameters.nodes.shape == (4, 3)

imported = deck.to_controller()
assert imported.solver.get_step_names() == []
assert imported.initialize().get_num_gc_dofs() == 1
(load_name,) = imported.definition.loads
step = fe.WorkCondition("bend", {load_name: fe.PressureParameters(0.01)})
imported.solver.add_step(step)
assert imported.solve()[0].converged
```

C++ 对应入口为 `torchfea::inp::FeaInp::from_controller(*controller)`。[导出器](../../src/kernel/inp/export.cpp)采用以下规则。

-   **工况与增量。** 注册顺序须形成连续工况链，从第二步开始，父工况为前一步。分支工况需要逐条路径导出。静力步默认 `nlgeom=True`、`initial_increment=0.1`、`minimum_increment=1e-6`、`maximum_increment=0.1`、`maximum_increments=1000`。每个工况须提供全部载荷参数。
-   **输入版本。** C++ 优先使用已初始化的工作装配，初始化前由定义创建临时装配。Python 通过 [`controller._native()`](../../python/torchfea/controller.py) 使用当前定义和已注册工况。修改几何或材料后先重新初始化，使两种入口导出同一版本。
-   **单元与材料。** 每个零件内的单元从 1 开始连续编号。曲面、材料分区和载荷沿用新编号。互不重叠的材料分区生成 `*Elset` 和 `*Solid Section`。材料常数可逐单元变化，同一单元内的各积分点须一致。重叠材料、独立附加能量以及完整的工况树使用[原生模型存档](io.md)保存。
-   **载荷合并。** 压力按目标曲面、参考点载荷按点和分量、体力按实例、单元标签与方向分别合并。

## 模型与装配映射

| INP 数据                       | 内核表示                                                                   |
| ------------------------------ | -------------------------------------------------------------------------- |
| `*Node`                        | Part 参考坐标，原始标签映射到零起始节点行号                                |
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

## 弹簧、罚载荷、关节与接触

弹簧、罚载荷和接触默认可以导出。将罚关节换成理想连接器会改变模型刚度，因此带关节的模型需要显式开启最后一个参数 `p_native_interactions`。

```cpp
const auto job = torchfea::inp::FeaInp::from_controller(
    *controller, true, .1, 1e-6, .1, 1000, /*p_native_interactions=*/true);
job.to_inp("build/example/manual/interactions.inp");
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

## 原始记录与网格视图

[`RecordList`](../reference/inp.md#inprecordlist) 按顺序持有关键字记录，`select<T>()` 返回本层匹配记录的借用视图。`Part`、`Material`、`Assembly`、`Instance` 和 `Step` 通过 `NamedBlock` 持有各自的子记录。[`Mesh`](../reference/inp.md#inpmesh) 借用同层网格记录。直接使用视图时保留源文档，修改记录列表后重新建立视图。`to_part()` 或 `to_controller()` 完成后即可释放源文档。

`NodeSet` 和 `ElementSet` 共用 `LabelSet` 解析单条记录的数字标签和 `generate` 区间，跨记录名称引用由 `Mesh` 解析并排序去重。例如源节点标签为 `[10, 20, 40, 90]` 时，标签 `40` 对应节点行下标 `2`。关键字字段、记录的渲染和原文保留方法见 [INP 参考](../reference/inp.md)。
