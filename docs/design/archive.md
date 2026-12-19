# 模型与结果的序列化

[说明书目录](../README.md) · [内核架构](architecture.md) · [存档使用指南](../guide/io.md) · [读写器与类型](../reference/archive.md)

## 存档结构

[`archive::save()` 和 `archive::load()`](../../src/kernel/serialization/archive.cpp) 以 ZIP 成员组织数据。`format` 标识存档用途及格式版本，`model_hash` 关联模型与收敛结果。读取时核对格式标识和必需成员。

| 文件                                                      | `format`                  | 各自的专有成员                                                                                 |
| --------------------------------------------------------- | ------------------------- | ---------------------------------------------------------------------------------------------- |
| [模型 `.tfea`](../../src/kernel/controller.cpp)           | `TorchFEA.Model.4`        | `definition` 保存装配定义树，`solver` 保存求解选项、工况顺序、父工况名和每个工况的全部载荷参数 |
| [结果 `.tres`](../../src/kernel/solver/static/result.cpp) | `TorchFEA.StaticResult.2` | `work_condition` 保存完整目标，`gc` 保存平衡位移，`status` 保存线性求解后端和执行设备          |

模型与结果分别以各自最近一次正式发布的存档格式为基准。兼容修改沿用正式版编号。首次引入不兼容变更时采用下一编号，本次开发周期的后续修改沿用该编号，正式发布后更新基准。

[`AssemblyDefinition::model_hash()`](../../src/kernel/assembly/assembly.cpp) 对 `definition` 的原始字节计算 64 位 FNV-1a，编码为 16 位小写十六进制数。控制器保存模型时由当前定义计算，读取时对原始成员重新计算并核对。[求解器](../../src/kernel/solver/static/solver.cpp) 为结果记录工作装配定义快照的哈希。两者采用相同的序列化顺序。

## 字段编码

[`Writer`、`Reader` 和 `Record`](../../src/include/serialization/archive.h) 在每个成员内按相同顺序写入和读取字段。

| 数据       | 编码与生命周期                                                                                                |
| ---------- | ------------------------------------------------------------------------------------------------------------- |
| 数字与文本 | 小端 `int64_t` 和 `double`。文本和索引数组分别以字节数和元素个数为前缀                                        |
| 具名集合   | `named()` 依次记录集合大小及各项的名称和内容。`named_indices()` 用于具名索引列表                              |
| 张量       | `tensor()` 保存浮点类型、形状和脱离计算图的连续 CPU 数据。缺省张量标记为 `None`。读取时分配独立的 CPU 存储    |
| 字节缓冲区 | `Writer` 持有编码后的数据，`Reader` 通过 `string_view` 借用输入。调用方保留字节串至 `finish()` 确认成员已读完 |
| 嵌套记录   | `begin_record()` 返回的 `Record` 在作用域内管理嵌套深度，最多允许 64 层                                       |

## 定义序列化

```mermaid
flowchart TB
    A["AssemblyDefinition::serialize"] --> B["PartDefinition::serialize"]
    B --> C["TaggedDefinition::serialize 写入 C3D4"]
    C --> D["Element3DDefinition::write_fields 写入单元字段"]
    D --> E[".tfea 中的 definition"]
    E --> F["AssemblyDefinition::deserialize"]
    F --> G["PartDefinition::deserialize"]
    G --> H["ElementDefinition::deserialize"]
    H -->|读取类型名| I["从 ElementDefinition 注册表取得 C3D4 的读取函数"]
    I --> J["read_fields 恢复单元字段"]
```

[控制器](../../src/kernel/controller.cpp) 直接调用 [`AssemblyDefinition::serialize()` 和 `deserialize()`](../../src/kernel/assembly/assembly.cpp) 读写定义树。父定义按名称遍历子定义。写入时调用 `child->serialize(out)`，读取时调用对应的 `Definition::deserialize(in)`。

-   **类型名**　各可扩展类别中的具体定义用 `m_type` 声明名称，在各自的源文件中向所属定义基类注册。`get_type()` 向存档和 [C 接口](../../src/api/) 提供同一类型名。
-   **单元块**　[`TaggedDefinition::serialize()`](../../src/include/component.h) 统一写入类型名，再调用 `write_fields()`。例如 `C3D4Definition` 继承 [`Element3DDefinition`](../../src/kernel/part/elements/dimension3/element_3d.cpp) 的连接表、材料、分区和附加能量读写方法。[`ElementDefinition::deserialize()`](../../src/kernel/part/elements/base.cpp) 查表后创建具体单元定义，调用 `read_fields()` 恢复字段。
-   **嵌套材料**　[加权材料](../../modules/topology/weighted_material.cpp) 先写入比例张量，再调用 `m_material_def->serialize(out)` 写入基础材料。读取时由 [`MaterialDefinition::deserialize()`](../../src/kernel/part/elements/materials/base.cpp) 恢复基础材料。`TORCHFEA_ENABLE_TOPOLOGY` 控制加权材料与 [FSkew 附加能量](../../modules/topology/fskew_penalty.cpp) 的编译。

## 求解器、工况与单步结果

-   [`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 先写入 `StaticOptions`，再按注册顺序保存各工况及父工况名。根工况的父名称为空字符串。反序列化时按相同顺序调用 `add_step()`，恢复工况树。
-   [`WorkCondition`](../../src/kernel/assembly/work_condition.cpp) 在模型和单步结果中共用同一读写协议，记录名称和完整载荷参数表。[`LoadParameters`](../../src/kernel/assembly/loads/base.cpp) 记录类型名和一维 `m_values`，通过 `check_values()` 验证类型、维度和长度。例如 `PressureDefinition` 仅记录受力实例和曲面，`PressureParameters` 记录压力值，两者共用 `Pressure` 类型名。弹簧省略原长时，存档保留原有参数长度，由参考几何确定原长。
-   [`StaticResult`](../../src/kernel/solver/static/result.cpp) 仅写入收敛工况。正常加载后 `m_converged` 为真，`gc` 为一维 CPU 双精度张量。运行时计算图、几何缓存和刚度分解在后续分析中重建。

## 扩展类型注册

每个可扩展的定义基类维护独立注册表。文件保存类型名，读取时按所属类别查表。内置类型和拓扑模块在各自的 `.cpp` 中注册。自定义类型在首次读档和启动工作线程前完成注册。

| 基类                                                                                     | 注册示例                                                           | 注册内容                                       |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------- |
| [`LoadDefinition`](../../src/include/assembly/loads/base.h)                              | `LoadDefinition::register_type<PressureDefinition>()`              | 定义读取函数和工况参数构造函数                 |
| [`ConstraintDefinition`](../../src/include/assembly/constraints/base.h)                  | `ConstraintDefinition::register_type<CoupleDefinition>()`          | 约束定义读取函数                               |
| [`BoundaryDefinition`](../../src/include/assembly/boundarys/base.h)                      | `BoundaryDefinition::register_type<BoundaryConditionDefinition>()` | 边界定义读取函数                               |
| [`ElementDefinition`](../../src/include/part/elements/base.h)                            | `ElementDefinition::register_type<C3D4Definition>()`               | 创建空单元块并读取连接表和子定义               |
| [`MaterialDefinition`](../../src/include/part/elements/materials/base.h)                 | `MaterialDefinition::register_type<NeoHookeanDefinition>()`        | 材料定义读取函数                               |
| [`ElementEnergyDefinition`](../../src/include/part/elements/dimension3/element_energy.h) | `ElementEnergyDefinition::register_type<FSkewPenaltyDefinition>()` | 附加能量定义读取函数                           |
| [`BaseSurfaceDefinition`](../../src/include/part/surface/base_surface.h)                 | `BaseSurfaceDefinition::register_type<T3Definition>(0)`            | 面类型名称、节点数、积分分组顺序及面组构造函数 |

以 [`WeightedMaterial`](../../modules/topology/weighted_material.cpp) 为例，具体类的实现文件在匿名命名空间写入注册语句。

```cpp
namespace
{
    const bool registered = MaterialDefinition::register_type<WeightedMaterialDefinition>();
}
```

注册成功返回 `true`。同一类别的重复名称返回 `false`，保留首次登记的读取函数。面单元的节点数和积分分组顺序也需分别唯一。[自定义点弹簧算例](../../tests/cpp/test_component_parameters.cpp) 演示注册前后对同一份零件存档的读取。

定义类型匹配失败时，子定义、装配定义和模型的读取函数逐级返回空指针。载荷参数类型匹配失败时，模型读取返回空指针，结果读取返回空的 `StaticResult`。[命令行](../../applications/torchfea/application.cpp) 对未知类型返回退出码 `2`，[C 接口](../../include/torchfea.h) 返回 `TORCHFEA_IO_ERROR`。包含拓扑定义的存档需要链接[拓扑模块](topology.md)。
