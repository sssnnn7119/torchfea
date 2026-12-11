# TorchFEA 新内核架构

新内核围绕“模型定义 → 计算运行态 → 工况求解 → 结果与灵敏度”组织。模型描述几何、拓扑和组件关系，运行态负责把这些描述转成可计算的数据，求解器管理加载路径与平衡状态。

本文以 `rebuildcpp` 分支当前实现为基础，记录已确认的架构约定及其与现有代码的对应关系，末节汇总后续接口决策。

## 重构范围

**本次重构仅调整架构本身，算法沿用重构前的旧实现。** 调整范围包括职责划分、接口、数据组织、对象所有权和生命周期。

计算公式、单元离散与积分规则、本构关系、力与切线推导、约束处理、迭代与收敛策略、加载增量与回退规则，以及灵敏度计算方法均沿用旧实现，保持原有数值语义。接口和存储布局的调整以相同输入下的数值等价为验收依据，通过旧实现算例与数值对照验证。算法优化或替换作为独立任务讨论和实施。

## 1. 整体关系

```mermaid
flowchart LR
    C[FEAController：模型所有者] --> P[Part：参考网格与材料]
    C --> D[Assembly：问题定义]
    C --> A[Assembler：计算运行态]
    C --> S[StaticImplicitSolver：静力求解]
    P -. 输入 .-> A
    D -. 只读借用 .-> A
    W[WorkCondition：工况目标] --> S
    A <--> S
    S --> R[StaticResult：接受状态]
    S --> G[目标函数与设计灵敏度]
```

| 对象 | 职责 | 主要数据 |
| --- | --- | --- |
| `FEAController` | 管理源模型、运行态与求解器的生命周期 | Part 注册表、独占 Assembly、独占单个 Assembler、独占 Solver |
| `Part` | 描述共享参考网格 | 节点坐标、单元块、材料、节点集、曲面 |
| `Assembly` | 描述一个有限元问题 | 实例、参考点、载荷、约束、边界条件 |
| 组件 `Runtime` | 保存所属组件的运行缓存 | 几何映射、积分数据、已解析目标、自由度索引 |
| `Assembler` | 建立并协调计算运行态 | 组件运行对象、全局自由度布局、约束执行顺序、组装数据 |
| `WorkCondition` | 描述一个求解步骤的目标 | 工况名、各载荷的绝对目标参数、收敛位移 |
| `StaticImplicitSolver` | 管理步骤关系和求解过程 | 求解选项、父子步骤、计算结果、伴随分解缓存 |
| `StaticResult` | 保存某一步的接受状态 | GC、是否收敛、加载进度、伴随线性求解器 |

`FEAController` 通过成员 `m_assembly` 独占源 Assembly，通过 `m_solver` 独占当前静力求解器，并通过 `m_assembler` 独占唯一计算运行态。每个 Controller 对应一个模型、一套组件缓存和自由度编号；多个工况由其 Solver 在同一运行态上依次求解。

## 2. 模型如何表达

### 2.1 组件的共同协议

组件统一采用 **Definition、Parameters、Runtime** 三部分结构：

- `ComponentDefinition`：用 C++ 基础类型、枚举及 STL 标准数据结构表达拓扑、目标名称和组件引用。例如单元连接关系、实例引用的 Part 名称、压力作用的曲面名称。
- Parameters：保留具名参数结构体，每个数据成员均为 `torch::Tensor`。例如节点坐标 `m_nodes`、材料参数 `m_E` 与 `m_nu`、实例平移与旋转、压力值。
- `Runtime`：根据定义、参数和计算上下文建立的缓存。例如单元等参映射雅可比、参考形函数梯度、体积积分权重、全局自由度索引。

模板形式为 `TypedComponent<D, P, R, B = Component>`。每个 TypedComponent 统一持有 `m_definition`、`m_parameters` 和 `m_runtime`，`D`、`P`、`R` 分别指定定义、参数结构体和缓存类型，`B` 表示组件类别。参数为空的组件使用 `EmptyParameters`，缓存为空的组件使用 `EmptyRuntime`。

**所有 Definition 的数据成员遵循 STL 存储规则。** 名称使用 `std::string`，连接关系与离散选择使用标准容器，组件、子定义和参数记录通过标准智能指针建立引用。Tensor 数值输入由 Parameters 承载，Tensor 计算缓存由 Runtime 承载。组件在 `update()` 中按运行设备把 STL 拓扑转换为索引 Tensor，供几何映射、载荷和约束计算使用。

定义与参数通过 `get_definition()`、`set_definition()`、`get_parameters()`、`set_parameters()` 访问。Runtime 由组件的 `update()` 或准备流程构建和刷新，具体计算使用本组件的缓存；需要向调用方提供的数据通过相应的 `get_` 查询接口读取。

**参数结构体构造时，各 Tensor 字段统一使用 `clone()` 保存输入。** 结构体提供按字段复制的 `clone()`；组件构造与 `set_parameters()` 使用它隔离参数存储。具体 TypedComponent 的 `get_parameters()` 按值返回字段独立的参数副本，复制过程保留自动微分关系。参数更新统一经过 `set_parameters()` 和后续缓存刷新流程。

每个参数字段分别约定形状、单位、默认值和广播规则。不同物理量保留独立的具名 Tensor，例如材料的 `m_E`、`m_nu`，实例的 `m_translation`、`m_rotation`。具有设计自由度的字段按需启用梯度，固定参数同样使用 Tensor；可选字段可以为未定义 Tensor，保持原有默认语义。名称、连接关系和离散选择归入 Definition。

[`TypedComponent`](../src/include/model/component.h) 统一保存具体参数结构体和 Runtime。组件内部通过受保护的只读参数访问使用原有计算图；实例、压力、耦合和边界的缓存由各自的 Runtime 结构描述。

定义和参数属于模型输入，Runtime 属于由输入推导的运行数据。参数在进入组件时复制存储，参与设计灵敏度的缓存保留与原始参数输入之间的自动微分关系。

### 2.2 Part、单元与材料

[`Part`](../src/include/model/part.h) 的拓扑与几何分别保存在：

| 数据 | 内容 |
| --- | --- |
| `PartDefinition::m_elements` | 按名称保存的单元块指针；每块的 `ElementDefinition::m_elems` 使用 `std::vector<std::vector<int64_t>>` 保存局部连接关系，各行宽度与单元类型一致 |
| `PartDefinition::m_node_sets` | 按名称保存的 `std::vector<int64_t>`，表示零起始的局部节点索引集合 |
| `PartDefinition::m_surfaces` | 按名称保存的 `std::vector<std::array<int64_t, 3>>`，表示定向三角形的局部节点连接表 |
| `PartParameters::m_nodes` | 参考节点坐标 Tensor，形状 `[node, 3]`，保留几何设计变量的计算图 |

`BaseElement` 以自然坐标积分规则描述单元计算。实例创建计算对象时传入单元定义、参数和已有积分规则；`update(nodes, offset)` 结合实例节点与全局偏移，刷新该对象自身的 `ElementRuntime`。Runtime 保存积分规则、等参映射雅可比、参考形函数梯度、体积权重、自由度索引及材料计算对象。原有等参映射、数值积分和本构计算公式继续沿用。

材料通过 `MaterialsBase` 提供应变能密度、第一类 Piola 应力 `P` 和一致本构切线。`build_runtime()` 为单元运行态创建独立材料参数，同时保留与设计变量的自动微分关系。

### 2.3 Assembly 与实例

[`AssemblyDefinition`](../src/include/model/assembly.h) 按名称保存实例、载荷定义、参考点、约束定义和边界定义。实例以 Part 名称建立引用，平移和旋转决定参考网格在装配中的位置；同一个 Part 可以被多个实例使用。

装配成员按以下方式保存输入：

| 成员 | Definition | Parameters |
| --- | --- | --- |
| 实例 | `InstanceDefinition` | `InstanceParameters` |
| 参考点 | `ReferencePointDefinition` | `ReferencePointParameters` |
| 约束 | 具体 `ConstraintDefinition` | 对应的具体参数结构体，当前 Couple 使用 `EmptyParameters` |
| 边界条件 | 具体 `BoundaryDefinition` | 对应的具体参数结构体，当前零位移边界使用 `EmptyParameters` |
| 载荷 | 具体 `LoadDefinition` | 由 `WorkCondition` 按载荷名称提供 |

所有装配成员统一通过 `std::unique_ptr<const ...>` 持有定义和参数记录：实例与参考点使用具体指针类型，载荷、约束和边界使用对应的基类指针。配置独占这些输入，指针均须有效；参数为空的组件显式登记 `EmptyParameters`。创建计算组件后，Assembler 先设置所登记的参数，再调用 `update()` 建立 Runtime，并检查具体参数类型。载荷参数沿工况加载路径更新。

`AssemblyDefinition` 采用移动语义。调用 `FEAController(std::move(definition), parts)` 构建控制器，或通过 `controller.get_assembly().set_definition(std::move(definition))` 替换装配配置，调用方通过构造新的配置完成后续替换。读取配置时借用 `const AssemblyDefinition &`，有效期持续到配置替换或 Assembly 销毁。

`FEAController` 构造时按指定 device 初始化唯一的 `m_assembler`，通过 `get_assembler()` 取得借用引用。Controller 以 `unique_ptr` 分别持有一个 Assembly、一个 Assembler 和一个 Solver。Assembler 通过 `const Assembly &` 借用源装配，后续模型更新读取最新配置；`update()` 刷新缓存时保持 Assembler 对象地址稳定。借用的模型与运行态引用在 Controller 存活期间有效。

## 3. 运行态与自由度

### 3.1 构建和更新

[`Assembler`](../src/include/model/assembler.h) 按以下顺序建立运行态：

1. 创建实例与参考点，计算放置后的参考几何，分配完整坐标区间。
2. 创建载荷运行对象，解析目标实例与集合。
3. 创建运动学约束，根据输入、输出自由度确定依赖顺序。
4. 应用边界条件，确定独立自由度与固定分量。
5. 保存自由度映射和组件缓存，供能量、残差与切线计算使用。

`update()` 先构建一份新的运行数据，成功后替换原运行数据，并增加 `get_revision()`。修改几何、材料、实例放置或组件定义后，调用方通过此入口刷新计算状态。

组件 Runtime 保存局部计算缓存，Assembler 保存全局自由度映射、组件组织和约束执行顺序。Assembler 通过 `unique_ptr` 独占实例、参考点、载荷、约束和边界计算对象，各实例独占自己的单元计算对象。各组件通过自己的更新流程刷新缓存，Assembler 协调更新依赖。

Runtime 按计算实例归属。同一 Part 在不同 Instance 或 Assembler 下使用时，各计算组件分别持有与自身几何、device 和自由度偏移匹配的 Runtime。共享源单元块的定义和参数时，实例相关缓存由对应的单元计算组件持有。

Controller 保活源 Part，并独占源 Assembly；各运行态只读借用 Assembly。Controller 销毁时先释放 Solver，再释放 Assembler，最后释放 Assembly 与 Part 注册表。参数在构造和设置时执行 `clone()`，隔离外部输入存储；内部 Runtime 可以只读复用本组件参数或其派生数据。模型输入的修改通过更新流程同步至相关 Runtime，几何设计参与的映射雅可比、梯度和积分权重保持可微关系。

### 3.2 GC 与 RGC

- **RGC**：完整位移向量。实例节点各有三个平移分量，参考点具有三个平移和三个旋转向量分量。
- **GC**：参与平衡求解的独立位移分量。

`gc_to_rgc()` 将 GC 填入完整向量，按依赖顺序重建约束从属分量，再应用固定分量。`get_rgc_slice(name)` 给出实例或参考点在完整向量中的半开区间。

当前边界条件表示指定分量固定为零。`Couple` 以参考点驱动节点的有限转动刚性运动，并在残差和切线中计入运动学映射的影响。

### 3.3 Tensor 约定

| 数据 | 形状与语义 |
| --- | --- |
| 参考节点 | `[node, 3]` |
| 运行时单元连接矩阵 | 由 STL 拓扑生成，`[element, node]`，`int64`，零起始局部节点索引 |
| 运行时曲面连接矩阵 | 由 STL 拓扑生成，`[face, 3]`，`int64`，三角形节点顺序决定方向 |
| GC / RGC | 一维 `float64` 向量，位于运行态指定的 device |
| 等参映射雅可比 | `[element, quadrature, 3, 3]` |
| 参考形函数梯度 | `[element, quadrature, node, 3]` |
| 参考体积积分权重 | `[element, quadrature]` |
| 变形梯度 | `[element, quadrature, 3, 3]` |
| COO 切线 | 索引 `[2, nnz]`，数值 `[nnz]` |

查询接口按各自契约交付引用或结果 Tensor。`const` 引用表达只读借用，副本隔离由显式的数据复制保证。参数查询统一通过结构体的按字段 `clone()` 交付独立副本，保留计算图；其他查询接口在声明中明确存储和有效期约定。

## 4. 从组件计算到全局组装

[`EnergyProvider`](../src/include/model/energy_provider.h) 统一实例和载荷的计算接口：给定完整位移，返回势能、局部力贡献，或同一状态下的力与一致切线。

实例在各积分点计算变形梯度，调用材料本构，再积分得到内力和切线。载荷计算外力及其随位移变化的切线。Assembler 汇总各组件贡献，采用以下符号约定：

```text
总势能 Π = 应变能 − 外载势
平衡残差 R = 内力 − 外力
切线 K = ∂R / ∂GC
```

完整坐标接口 `assemble_rgc_force()` 和 `assemble_rgc_system()` 提供完整残差及切线，支持反力等后处理。独立坐标接口 `assemble_gc_force()` 和 `assemble_gc_system()` 将约束贡献逆序映射至独立分量，形成求解系统。

`ForceContribution` 保存带全局索引的力项；`ForceAndTangent` 进一步保存 COO 切线项；`System` 表示全局组装结果。稀疏矩阵构造时合并重复条目。

## 5. 工况与静力求解

`FEAController` 通过 `unique_ptr<StaticImplicitSolver>` 持有当前求解器。构造 Controller 时可以传入 `StaticOptions`，后续通过 `get_solver()` 配置工况，或通过 `set_solver()` 转交新的求解器。求解器借用引用在替换或 Controller 销毁前有效。

`controller.solve(gc0)` 使用内部唯一 Assembler 执行当前求解器的工况树；`controller.get_sensitivity(name, design, objective)` 在同一运行态上调用伴随入口。Controller 管理所有权和调用关系，Newton、增量控制和伴随计算沿用求解器已有实现。每次求解保留最新工况状态，参数变化后按原有流程先刷新运行态，再求解和计算灵敏度。

[`StaticImplicitSolver`](../src/include/solver/static/solver.h) 通过 `add_step()` 注册步骤。第一步从根状态开始，后续步骤默认延续前一步，也可以指定一个已注册步骤作为父步骤，形成分支加载路径。

每个 `WorkCondition` 提供全部已注册载荷的绝对目标参数结构体。`Assembler::apply(parent, target, alpha)` 根据父工况与目标工况计算当前参数，再通过组件的 `set_parameters()` 应用；各载荷类型负责自己的插值规则，`alpha` 表示父状态到目标状态的绝对进度。各 Tensor 字段沿用原有加载和插值算法。

一次求解包含：

1. 从父步骤的收敛 GC 或根初始猜测出发。
2. 尝试一个加载增量，执行 Newton 平衡迭代与势能回溯线搜索。
3. 接受成功增量并增长步长；失败时缩小增量重试。
4. 保存接受状态与加载进度，到达目标后标记收敛。

结果按步骤注册顺序返回。达到目标的步骤会将收敛 GC 写入 `WorkCondition`；未达到目标的步骤通过 `StaticResult` 保留最后接受状态，其后代步骤保持跳过状态。

`SparseSolver` 负责稀疏线性系统求解与分解复用，提供自动直接求解选择、PARDISO、Eigen SparseLU 和 CG。静力求解流程与具体线性求解后端分开组织。

## 6. 设计变量与伴随灵敏度

组件参数结构体中的 Tensor 字段 `p` 是连续模型输入和灵敏度求导的统一入口。几何、材料、放置和载荷通过 `set_parameters()` 更新，再按依赖关系刷新 Runtime。参数设置和缓存构建保留自动微分关系，Newton 迭代在关闭梯度记录的环境中计算平衡位移。

Controller 的 `get_sensitivity(step_name, design, objective)` 在收敛状态上计算隐式平衡响应，参数 Tensor 可以作为求导目标传入。目标函数接收运行态和 GC，返回一个标量，可以同时使用位移、几何及完整坐标残差等信息。

求导目标使用传入构造函数或 `set_parameters()` 的原始参数 Tensor。内部参数字段经 `clone()` 与该输入连接，梯度沿复制操作回传至输入；`get_parameters()` 返回的查询副本用于读取和组织下一次参数更新，求导时仍使用实际进入本轮模型计算的输入 Tensor。

以组件参数 `p` 为设计量，平衡条件为 `R(gc, p) = 0`，则：

```text
Kᵀ λ = ∂J/∂gc
dJ/dp = ∂J/∂p − λᵀ ∂R/∂p
```

求解器按工况缓存转置切线的分解，供同一平衡状态上的目标计算复用。灵敏度入口校验最近求解使用的 Assembler、运行态版本和工况收敛状态；设计 Tensor 需要启用梯度。

优化的一轮执行顺序为：通过 `set_parameters()` 设置参数结构体 → 更新 Assembler 与组件 Runtime → 求解工况 → 计算目标与参数灵敏度 → 根据梯度更新目标参数字段，进入下一轮。

若优化器使用独立设计变量 `x`，则通过可微映射 `p(x)` 构造组件参数，并沿参数与 Runtime 的计算图取得 `dJ/dx`。参数字段统一为 Tensor 和统一更新入口属于数据组织调整，伴随方程及求导方法沿用旧实现。

运行态保存当前应用的载荷。`solve()` 结束时对应最后处理的步骤，`get_sensitivity()` 会应用指定工况的完整目标载荷。针对某一步进行后处理时，应同时使用该步 GC 和对应载荷状态。

## 7. 代码布局与当前实现范围

| 路径 | 内容 |
| --- | --- |
| `src/include/controller.h`、`src/kernel/controller.cpp` | 模型、运行态和求解器的生命周期管理及求解入口 |
| `src/include/model/`、`src/kernel/model/` | 模型协议、定义、组件和运行态组装 |
| `model/elements/dimension3/` | 三维实体单元及积分规则 |
| `model/elements/materials/` | 本构接口与具体材料 |
| `model/loads/`、`model/constraints/`、`model/boundarys/` | 载荷、运动学约束与边界条件 |
| `src/include/solver/`、`src/kernel/solver/` | 稀疏线性求解与静力求解 |
| `example/kernel/` | 直接调用内核的完整算例 |
| `tests/cpp/` | 单元积分、耦合、组装、工况分支与灵敏度验证 |

`model/` 子路径分别位于头文件和实现目录下，具体类型采用配对的同名头文件与源文件。

当前 CMake 构建 C++20 静态库 `torchfea_kernel`，依赖外部 LibTorch。已接入 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，`LinearElastic` 材料、随动压力、参考点刚性耦合，以及节点和参考点的零位移边界。当前 `LinearElastic` 采用 Green–Lagrange 应变的 St. Venant–Kirchhoff 能量形式。

现有 CTest 包含 `solid_elements`、`couple`、`static_kernel` 和 `component_parameters` 四组验证，覆盖积分体积、形函数梯度、有限转动耦合、能量与力的一致性、切线差分、分支步骤，以及材料和几何设计的伴随差分对照。参数与运行态验证进一步覆盖输入和查询副本隔离、原始 Tensor 的梯度回传，以及多实例及不同 Controller 之间的缓存独立性，并验证每个 Controller 只持有一个地址稳定的 Assembler。

扩展具体单元时提供自然坐标积分规则；扩展材料时提供能量、应力、切线和运行参数构建；扩展载荷时提供目标定义、参数插值与能量响应；扩展约束时提供自由度依赖、运动学重建及力与切线映射。

## 8. 下一步编码的讨论点

下面的议题沿用当前职责划分，讨论结果可以直接转成接口和实现任务。

| 议题 | 当前基础 | 需要确定的决策 |
| --- | --- | --- |
| 三部分组件的扩展 | TypedComponent 统一持有 Definition / Parameters / Runtime；Parameters 的数据成员全部是 Tensor，现有组件已接入 | 后续新增组件的字段和更新依赖 |
| 参数与工况组织 | 组件使用具名 Tensor 字段接收连续输入，工况按载荷名称提供目标参数结构体 | 工况更新和模型更新的范围；新增字段的形状与广播规则 |
| 更新与所有权契约 | 参数构造、设置与查询统一使用 `clone()`；组件持有局部 Runtime，Assembler 组织全局运行数据 | 参数修改如何统一进入缓存刷新与版本更新流程；其他输入和查询的存储及有效期约定 |
| 工况结果与后处理 | 结果保存 GC 和进度，运行态保存当前载荷 | 如何统一取得某一步的几何、位移、反力和积分点结果，并应用对应工况状态 |
| 公共接口命名 | 属性查询采用 `get_` / `set_`，缓存刷新统一使用 `update` | 新增接口保持相同的属性与计算动作命名 |
| 文档与构建入口 | 当前内核由根 CMake 构建，README 和打包配置仍保留旧版内容 | 同步当前架构、编码规范和构建入口，并确定后续包装与发布的范围 |

编码细节沿用 [C++ 编码规范](CODING_RULES.md)：类型使用大驼峰，函数与文件使用蛇形，形参加 `p_`，成员加 `m_`，显式使用 `this->`；接口注释说明 Tensor 形状、索引、所有权和计算图关系。
