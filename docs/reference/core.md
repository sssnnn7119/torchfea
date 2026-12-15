# 控制器与公共协议 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/controller.md)

控制器持有装配定义、工作装配与求解器。独立的[灵敏度分析器](solver.md#staticsensitivityanalyzer)接收定义与结果。公共协议分为定义、输入参数、组件本体和能量接口。

| 职责                     | 类型                                                 |
| ------------------------ | ---------------------------------------------------- |
| 定义、当前装配和求解入口 | [`FEAController`](core.md#feacontroller)             |
| 定义树的共同根类型       | [`ComponentDefinition`](core.md#componentdefinition) |
| 带类型标识的定义         | [`TaggedDefinition`](core.md#taggeddefinition)       |
| 张量输入的共同根类型     | [`ComponentParameters`](core.md#componentparameters) |
| 空参数基类               | [`EmptyParameters`](core.md#emptyparameters)         |
| 本体的准备与设备协议     | [`Component`](core.md#component)                     |
| 装配下具有坐标区间的组件 | [`AssemblyMember`](core.md#assemblymember)           |
| 势能、力及一致切线接口   | [`EnergyProvider`](core.md#energyprovider)           |
| 组装前的力条目           | [`ForceContribution`](core.md#forcecontribution)     |
| 同一次求值的力和稀疏切线 | [`ForceAndTangent`](core.md#forceandtangent)         |

## 类型与成员

### FEAController

[C++ 声明](../../src/include/controller.h#L14) · [Python 类型](../../python/torchfea/controller.pyi#L14)

-   构造　[`FEAController(p_definition, p_options)`](../../src/include/controller.h#L21)
-   值成员　`m_assembly_def` → `AssemblyDefinition`
-   共享持有　`m_assembly` → `Assembly`
-   独占　`m_solver` → `StaticImplicitSolver`
-   [通用方法](README.md#通用方法)　`get_definition`

| 方法                                                                  | 作用                                                                   |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| [`has_assembly()`](../../src/include/controller.h#L45)                | 查询常驻装配的创建状态                                                 |
| [`get_assembly()`](../../src/include/controller.h#L55)                | 借用已初始化的常驻装配                                                 |
| [`get_solver()`](../../src/include/controller.h#L65)                  | 借用当前静力求解器                                                     |
| [`set_solver(p_solver)`](../../src/include/controller.h#L70)          | 接收独占指针并替换当前求解器与工况树                                   |
| [`save_model(p_path)`](../../src/include/controller.h#L75)            | 将装配定义和求解器工况树写入同一份 `.tfea` 存档                        |
| [`load_model(p_path, p_devices)`](../../src/include/controller.h#L82) | 恢复完整装配定义、求解选项、工况关系及各工况的载荷参数。可指定工作设备 |
| [`initialize()`](../../src/include/controller.h#L87)                  | 按定义创建 CPU 装配、绑定组件、分配坐标，清空上次结果                  |
| [`solve(p_gc0)`](../../src/include/controller.h#L94)                  | 按根工况初值求解，按登记顺序返回所有工况的结果                         |
| 私有 · [`_has_complete_loads()`](../../src/include/controller.h#L102) | 按名称和类型核对每个工况的载荷参数与装配中的全部载荷                   |

### ComponentDefinition

[C++ 声明](../../src/include/component.h#L80) · [Python 类型](../../python/torchfea/component.pyi#L20)

| 方法与访问范围                                                                         | 作用                                         |
| -------------------------------------------------------------------------------------- | -------------------------------------------- |
| [`serialize(p_out)`](../../src/include/component.h#L88)                                | 纯虚函数。由具体定义写入字段和子定义         |
| 受保护 · [`_add(p_children, p_definition, p_name)`](../../src/include/component.h#L97) | 向命名表写入具体子定义，空名按类型和序号生成 |

### TaggedDefinition

[C++ 声明](../../src/include/component.h#L119) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

| 方法与访问范围                                                       | 作用                                         |
| -------------------------------------------------------------------- | -------------------------------------------- |
| [`get_type()`](../../src/include/component.h#L122)                   | 取得具体定义的稳定类型名                     |
| [`serialize(p_out)`](../../src/include/component.h#L126)             | 统一写入类型名，再调用具体定义的字段写入方法 |
| 受保护 · [`write_fields(p_out)`](../../src/include/component.h#L131) | 由派生定义写入本类型的字段和子记录           |

### ComponentParameters

[C++ 声明](../../src/include/component.h#L48) · [Python 类型](../../python/torchfea/component.pyi#L10)

| 方法与访问范围                                                          | 作用                                     |
| ----------------------------------------------------------------------- | ---------------------------------------- |
| 受保护 · [`_detach_tensor(p_value)`](../../src/include/component.h#L58) | 提供脱离计算图的张量视图，缺省值保持为空 |
| 受保护 · [`_clone_tensor(p_value)`](../../src/include/component.h#L67)  | 在 CPU 上复制输入张量，同时保留梯度历史  |

### EmptyParameters

[C++ 声明](../../src/include/component.h#L75) · [Python 类型](../../python/torchfea/component.pyi#L17) · 继承 [`ComponentParameters`](core.md#componentparameters)

空参数基类。

### Component

[C++ 声明](../../src/include/component.h#L135) · [Python 类型](../../python/torchfea/component.pyi#L44)

-   值成员　`m_device`
-   [通用方法](README.md#通用方法)　`prepare`、`set_required_DoFs`、`get_definition`

| 方法与访问范围                                                                     | 作用                                                   |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------ |
| [`get_device()`](../../src/include/component.h#L162)                               | 读取当前组件的计算设备                                 |
| 受保护 · [`_initial_parameters(p_parameters)`](../../src/include/component.h#L169) | 从定义取得初值，数值阶段分离计算图，可微阶段保留计算图 |

### AssemblyMember

[C++ 声明](../../src/include/component.h#L181) · 继承 [`Component`](core.md#component)

-   弱引用　`m_parent` → `Assembly`
-   值成员　`m_rgc_slice`
-   [通用方法](README.md#通用方法)　`get_parent`

| 方法与访问范围                                                            | 作用                                       |
| ------------------------------------------------------------------------- | ------------------------------------------ |
| [`get_num_rgc_dofs()`](../../src/include/component.h#L188)                | 返回完整坐标数量                           |
| [`get_rgc_slice()`](../../src/include/component.h#L196)                   | 返回完整坐标区间 [begin,end)               |
| 受保护 · [`bind_parent(p_parent)`](../../src/include/component.h#L179)    | 保存指向父组件的弱引用，并按需连接下级组件 |
| 受保护 · [`_get_required_rgc_dofs()`](../../src/include/component.h#L209) | 提供本组件所占的完整坐标数                 |

### EnergyProvider

[C++ 声明](../../src/include/energy_provider.h#L45) · [Python 类型](../../python/torchfea/component.pyi#L36)

-   [通用方法](README.md#通用方法)　`get_potential_energy`、`get_force`、`get_force_and_tangent`

### ForceContribution

[C++ 声明](../../src/include/energy_provider.h#L12) · [Python 类型](../../python/torchfea/component.pyi#L23)

-   张量　`m_indices`、`m_values`

### ForceAndTangent

[C++ 声明](../../src/include/energy_provider.h#L19) · [Python 类型](../../python/torchfea/component.pyi#L29)

-   值成员　`m_force` → `ForceContribution`
-   张量　`m_indices`、`m_values`

| 方法                                                                                            | 作用                                                         |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| [`dense_coo_indices(p_indices)`](../../src/include/energy_provider.h#L28)                       | 将 n 个坐标扩展为行优先的稠密切线索引 [2,n²]                 |
| [`coo_indices(p_connectivity, p_num_nodes, p_offset)`](../../src/include/energy_provider.h#L40) | 按有序节点对生成 3×3 块的 COO 坐标，以及局部块到全局块的映射 |
