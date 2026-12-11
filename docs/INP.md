# INP 文档与模型导入

`torchfea::inp::FeaInp` 持有一个 Abaqus 文档。记录层负责关键字、数据与原始文本，导入层将 Part 转换成当前内核的 Definition 和 Parameters。记录解析和输出沿用重构前的实现。

## 读写文档

```cpp
#include "inp/inp.h"

const auto deck = torchfea::inp::FeaInp::from_inp("example/models/C3D4.inp");
deck.to_inp("build/C3D4_copy.inp");
```

未修改的记录保留原始文本，包括注释、换行、未知关键字以及符号数据。`get_content()` 提供可编辑或只读的记录集合；通过 `select<T>()` 取得当前层级的具名记录。修改类型化字段后，输出重新生成该记录的字段，并保留原有未知选项。Part、Material、Assembly、Instance 和 Step 按原有块层级组织。

## 导入原生 Part

```cpp
const auto parts = deck.to_parts();
const auto part = parts.at("final_model");
const auto design = part->get_nodes().requires_grad_(true);
part->set_parameters(torchfea::PartParameters(design));
```

`to_parts()` 返回 `std::map<std::string, std::shared_ptr<torchfea::Part>>`，其中保存独立的模型输入。坐标使用 CPU float64；Assembly 更新时按计算设备准备 Runtime。调用方将这些 Part 交给 Controller 的注册表，并在 InstanceDefinition 中直接引用。

| INP 数据 | 内核表示 |
| --- | --- |
| `*Node` | 按节点块顺序保存坐标；显式标签映射到零起始节点行号 |
| `*Element` | STL 连接关系和单元标签；原 Abaqus 单元标签减一，保留稀疏编号 |
| `*Nset` | `PartDefinition::m_node_sets` 中的节点行号 |
| `*Elset` | `PartDefinition::m_element_sets` 中的单元标签 |
| `*Surface, type=ELEMENT` | 单元标签集合与零起始 Abaqus 面号；`S1` 对应 `0` |
| `*Solid Section` | 按材料区域划分源单元块，每个块持有一个材料模型 |

集合支持重复块、节点或单元块的隐式集合、`generate` 范围和嵌套集合，成员按原有规则去重排序。标签映射保留 64 位整数精度。导入检查重复标签、未知集合、循环引用、缺失材料、区域重叠和未分配材料的单元。

单元支持 C3D4、C3D6、C3D8、C3D10、C3D15 和 C3D20，使用各自既有的形函数、面节点顺序和积分规则。单一区域按单元类型命名块；多个区域使用“单元类型:区域序号”命名，每个块的定义保留原有单元标签。跨材料区域的面仍按标签选择。

## 材料

已有 `*Elastic` 转换为 LinearElastic。本次新增 `*Hyperelastic, neo hooke`，转换为 NeoHookeanParameters：

\[
\mu = 2 C_{10}, \qquad \kappa = 2 / D_1.
\]

`C10` 和 `D1` 使用有限正值。当前 NeoHookean 沿用原可压缩等容分解形式：

\[
W(F)=\frac{\mu}{2}\left(J^{-2/3}\operatorname{tr}(F^T F)-3\right)
     +\frac{\kappa}{2}(J-1)^2, \qquad J=\det F.
\]

模型持有 Definition 和 Tensor Parameters；NeoHookeanRuntime 复制模量并完成能量、第一类 Piola 应力及一致切线计算。参数和 Runtime 的复制保留输入计算图，采用当前内核的 `[element,quadrature,...]` 轴顺序。记录层仍可保存其他材料关键字，原生导入目前支持上述两种材料。

## 组装与求解

`deck.to_controller()` 创建 Part 注册表和每个 Part 的单位放置实例。`deck.to_controller(false)` 创建仅注册 Part 的 Controller，供调用方进一步定义装配；自定义完整装配也可以直接使用 `to_parts()`。`to_controller()` 可传入 StaticOptions 和计算设备。

INP 中的装配、工况和其他分析关键字作为文档记录保存。求解所需的实例、载荷、边界、耦合和工况由原生接口配置。完整流程见 [C3D4 算例](../example/kernel/pressure_test.cpp)。

原生模型转 INP 分析任务、密度参与的载荷、其他材料及分析关键字的自动转换，后续按组件逐项接入。模型与结果的持久化接口另行迁移。
