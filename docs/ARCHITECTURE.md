# TorchFEA 新内核架构

新内核围绕“模型定义 → 计算运行态 → 工况求解 → 结果与灵敏度”组织。模型描述几何、拓扑和组件关系，运行态负责把这些描述转成可计算的数据，求解器管理加载路径与平衡状态。

本文以 `rebuildcpp` 分支当前实现为基础，记录已确认的架构约定及其与现有代码的对应关系，末节汇总后续接口决策。

## 重构范围

**本次重构仅调整架构本身，算法沿用重构前的旧实现。** 调整范围包括职责划分、接口、数据组织、对象所有权和生命周期。

计算公式、单元离散与积分规则、本构关系、力与切线推导、约束处理、迭代与收敛策略、加载增量与回退规则，以及灵敏度计算方法均沿用旧实现，保持原有数值语义。接口和存储布局的调整以相同输入下的数值等价为验收依据，通过旧实现算例与数值对照验证。算法优化或替换作为独立任务讨论和实施。

## 1. 整体关系

```mermaid
flowchart LR
    C[FEAController：模型与求解器所有者] --> D[Assembly：装配模型]
    C --> S[StaticImplicitSolver：静力求解]
    D --> P[Part：参考网格与材料]
    D --> I[AssemblyDefinition：装配输入]
    D --> A[AssemblyRuntime：装配运行态]
    P -. 输入 .-> A
    I -. 输入 .-> A
    W[WorkCondition：工况目标] --> S
    A <--> S
    S --> R[StaticResult：接受状态]
    S --> G[目标函数与设计灵敏度]
```

| 对象 | 职责 | 主要数据 |
| --- | --- | --- |
| `FEAController` | 管理装配模型与求解器的生命周期 | 独占 Assembly、独占 Solver |
| `Part` | 描述共享参考网格 | 节点坐标、单元块、材料、节点集、曲面 |
| `Assembly` | 持有一个有限元问题的输入和运行态 | Part 注册表、AssemblyDefinition、按设备索引的 AssemblyRuntime |
| 组件 `Runtime` | 保存所属组件的运行缓存 | 几何映射、积分数据、已解析目标、自由度索引 |
| `AssemblyRuntime` | 建立并协调计算运行态 | 组件运行对象、全局自由度布局、约束执行顺序、组装数据 |
| `WorkCondition` | 描述一个求解步骤的目标 | 工况名、各载荷的绝对目标参数、收敛位移 |
| `StaticImplicitSolver` | 管理步骤关系和求解过程 | 线程设备、就绪工况、父子关系、计算结果 |
| `StaticResult` | 保存某一步的接受状态 | GC、是否收敛、加载进度、线性求解后端 |

Assembly 以 `m_parts` 管理命名 Part。`FEAController` 通过 `m_assembly` 独占 Assembly，通过 `m_solver` 独占当前静力求解器。Assembly 以 `m_definition` 保存装配输入，以 `m_runtimes` 按设备持有 AssemblyRuntime。每个设备准备一份几何和自由度编号，多个工作线程可以在同一份几何上求解独立工况。

## 2. 模型如何表达

### 2.1 组件的共同协议

组件统一采用 **Definition、Parameters、Runtime** 三部分结构：

- `ComponentDefinition`：用 C++ 基础类型、枚举及 STL 标准数据结构表达拓扑、目标名称和组件引用。例如单元连接关系、实例直接持有的 Part 指针、压力作用的曲面名称。
- Parameters：保留具名参数结构体，每个数据成员均为 `torch::Tensor`。例如节点坐标 `m_nodes`、材料参数 `m_E` 与 `m_nu`、实例平移与旋转、压力值。
- `Runtime`：根据定义、参数和计算上下文准备数据，并独立执行所属组件的计算。运行数据包括等参映射雅可比、形函数梯度、积分权重和自由度索引；运行方法包括能量、力、切线、本构及运动学映射。

模板形式为 `TypedComponent<D, P, R, B = Component>`。每个 TypedComponent 统一持有 `m_definition`、`m_parameters` 和按设备索引的 `m_runtimes`，`D`、`P`、`R` 分别指定定义、参数结构体和缓存类型，`B` 表示组件类别。参数为空的组件使用 `EmptyParameters`，缓存为空的组件使用 `EmptyRuntime`。

**所有 Definition 的数据成员遵循 STL 存储规则。** 名称使用 `std::string`，连接关系与离散选择使用标准容器，组件、子定义和参数记录通过标准智能指针建立引用。Tensor 数值输入由 Parameters 承载，Tensor 计算缓存由 Runtime 承载。模型的 `build_runtimes()` 将输入转交 Runtime，由 Runtime 按设备准备索引和数值副本，并执行几何映射、载荷及约束计算。

定义在对象构造时确定，通过 `get_definition()` 只读借用；参数通过 `get_parameters()`、`set_parameters()` 按字段复制存储。Runtime 由组件的 `build_runtimes()` 或准备流程构建和刷新，具体计算使用本组件的缓存；需要向调用方提供的数据通过相应的 `get_` 查询接口读取。

**参数结构体构造时，各 Tensor 字段统一使用 `clone()` 保存输入。** 结构体提供按字段复制的 `clone()`；组件构造与 `set_parameters()` 使用它隔离参数存储。具体 TypedComponent 的 `get_parameters()` 按值返回字段独立的参数副本，复制过程保留自动微分关系。参数更新统一经过 `set_parameters()` 和后续缓存刷新流程。

每个参数字段分别约定形状、单位、默认值和广播规则。不同物理量保留独立的具名 Tensor，例如材料的 `m_E`、`m_nu`，实例的 `m_translation`、`m_rotation`。具有设计自由度的字段按需启用梯度，固定参数同样使用 Tensor；可选字段可以为未定义 Tensor，保持原有默认语义。名称、连接关系和离散选择归入 Definition。

[`TypedComponent`](../src/include/component.h) 统一保存具体参数结构体和 Runtime。模型类保存输入并提供 `get_runtime()`；每个模型的 `build_runtimes` 根据父层传入的设备或该设备的几何上下文创建本层快照，再按名称链接下层模型返回的共享指针。Runtime 自行复制所需字段、准备设备数据并建立派生缓存。能量、力、切线、本构、自由度标记和约束求值均为 Runtime 方法。`set_parameters()` 保存新输入，显式刷新运行态后接入计算；模型参数查询仍返回独立副本。

每个 Runtime 通过 `get_device()` 报告自身计算设备。组件按 Runtime 报告的设备登记快照，`component.get_runtime(device)` 查询指定设备，省略参数时查询 CPU。Assembly 的无参入口查询 CPU Runtime。

Runtime 访问由模板统一实现，非 const 模型返回 `R &`，const 模型返回 `const R &`；具体模型继承这一对接口。多态基类的 Runtime 查询也由模板满足。组件引用可借用至该设备的下一次重建。使用 `auto snapshot = part.get_shared_runtime(device)` 保留只读共享指针，可在后续模型更新或销毁后继续使用该快照。

`Component` 提供输入管理协议，`TypedComponent` 管理各设备的快照指针，`TypedAssemblyComponent` 将定义、参数与对应设备的装配上下文传给 Runtime；`ComponentRuntime` 提供运行态的自由度协议，`EnergyProvider` 继承它并描述能量、力和切线贡献。每个 Runtime 与所属模型类写在同一个头文件，非内联实现写在同一个源文件。

定义和参数属于模型输入，Runtime 属于由输入推导的运行数据。计算所需 Runtime Tensor 具有独立存储，保留与原始参数输入之间的自动微分关系。每次构建使用当前输入重新生成快照。同一次构建中，共享同一 Part 或材料的分支复用该设备上刚构建的快照。

### 2.2 Part、单元与材料

[`Part`](../src/include/part/part.h) 的拓扑与几何分别保存在：

| 数据 | 内容 |
| --- | --- |
| `PartDefinition::m_elements` | `std::map<std::string, std::shared_ptr<BaseElement>>`，Part 持有共享源单元块；每块的 `ElementDefinition::m_elems` 使用 `std::vector<std::vector<int64_t>>` 保存局部连接关系，各行宽度与单元类型一致 |
| `ElementDefinition::m_element_labels` | `std::vector<int64_t>`，按连接表行序保存 Part 内的单元标签，供集合和曲面引用 |
| `PartDefinition::m_node_sets` | 按名称保存的 `std::vector<int64_t>`，表示零起始的局部节点索引集合 |
| `PartDefinition::m_element_sets` | 按名称保存的 `std::vector<int64_t>`，表示 Part 内的单元标签集合 |
| `PartDefinition::m_surfaces` | 按名称保存的 `std::vector<std::pair<std::vector<int64_t>, int64_t>>`，每项由单元标签集合和局部面号组成，沿用原有 Abaqus 面选择规则 |
| `PartParameters::m_nodes` | 参考节点坐标 Tensor，形状 `[node, 3]`，保留几何设计变量的计算图 |

`PartDefinition` 采用移动语义。通过 `Part(std::move(definition), parameters)` 移入已配置的定义；使用不同拓扑时，通过新定义构造另一个 Part。

曲面中的单元标签对应 `m_element_labels`，面号沿用原内核的零起始约定：`0` 对应 Abaqus `S1`，`1` 对应 `S2`，依此类推。`get_surface_connectivity()` 根据单元类型和连接关系提取面节点，保留原有三角形、四边形及二次单元中间节点顺序。压力积分使用原有 T3、Q4、T6、Q8 形函数与积分规则；用于显示的三角化连接表属于派生数据。

面单元沿用 `BaseSurface → T3 / T6 / Q4 / Q8` 的分层。Part 从命名 Abaqus 选择中提取面节点，按 T3、T6、Q4、Q8 顺序组织面单元模型。`Part::build_runtimes` 将设备上的参考节点传给各组面单元，将返回的 `SurfaceRuntime` 链接到该设备的 PartRuntime。定义保存提取后的 STL 连接表；Runtime 保存 Part 参考坐标下的面节点、形函数、积分权重、雅可比、面积因子、积分点、法向及局部自由度索引。

`PartRuntime::m_surfaces_runtimes` 按名称持有 `std::vector<std::shared_ptr<const SurfaceRuntime>>`。同一 Part 的所有实例、压力载荷及后续 contact 共享这些参考面单元。每次构造 Runtime 都从当前定义和参数完整准备计算数据。同一次准备过程中，同一设备上的实例和载荷共享新建的参考面。内部计算组件通过只读 Runtime 借用访问缓存，外部 Tensor 查询继续遵循副本隔离约定。

Part 的运行数据以 `std::shared_ptr<const PartRuntime>` 持有，其中 `m_elements_runtimes` 使用 `shared_ptr<const BaseElementRuntime>` 持有准备后的参考单元计算对象。AssemblyRuntime 按 Part 对象去重，在指定 device 上为每个 Part 准备一次计算数据；同一运行代内的各实例共享该 PartRuntime，材料或几何更新后，原运行代仍持有原有计算数据。

实例的旋转、平移和全局自由度偏移按实例保存，参考节点副本保存在共享的 PartRuntime 中。`InstanceRuntime::get_nodes()` 按需将 Part 参考节点映射到装配坐标系，返回保留计算图的独立结果。`PressureRuntime` 持有 Part 面单元引用、该实例的放置快照与偏移，以及独立的当前压力 Tensor，在计算时将参考面映射到实例并读取 Runtime 压力。后续 contact 复用 Part 参考面数据，当前变形几何、接触对及搜索状态归入对应的求解运行态。

`BaseElement` 是维度无关的模型接口，提供单元定义、边界拓扑和运行态准备入口；`BaseElementRuntime` 提供准备后的单元计算接口。各维度的单元类别分别持有自己的 Parameters 和 Runtime，对应 Runtime 实现该维度的运动学与积分计算。

`Element3D` 通过 `TypedComponent<ElementDefinition, EmptyParameters, Element3DRuntime, BaseElement>` 持有三维实体单元的数据。三维等参映射、变形梯度、体积积分、三维本构调用、自由度索引及力与切线计算归入 `Element3DRuntime`；`Element3DRuntime` 保存所需积分规则、雅可比、参考形函数梯度、体积权重、索引及独立材料 Runtime。C3D4 等具体类型提供自己的自然坐标积分规则和面节点表。

单元类型固定的节点数、面数、面节点顺序、形函数系数和积分表使用 `constexpr` 常量及 STL 数组，C3D20 的三维积分表生成循环在编译期完成。实体单元在积分点处的自然坐标导数，以及 T3 / T6 / Q4 / Q8 的形函数值与自然坐标导数，也由原有多项式在编译期求值并保存为固定表。面节点查询通过只读 `std::span` 借用静态数组；运行期将预计算表复制为共享的 Tensor 规则。Part 根据 PartParameters 将参考节点复制到运行设备，并调用各块的 `BaseElement::build_runtimes`。实体块向其材料模型请求同设备的材料 Runtime，再构造积分几何。`InstanceRuntime` 将位移转入 Part 坐标系，调用共享单元 Runtime，再将力与切线转回装配坐标系并添加编号偏移，沿用旧实现的坐标变换。依赖模型节点坐标的雅可比、物理坐标梯度及体积或面积积分数据在运行期计算并保留设计灵敏度关系，原有等参映射、数值积分和本构计算公式继续沿用。

材料模型根据自身类型和参数构造 `LinearElasticRuntime` 或 `NeoHookeanRuntime`，由材料 Runtime 提供应变能密度、第一类 Piola 应力 `P` 和一致本构切线。`LinearElasticRuntime` 准备弹性常数并独立完成本构计算，沿用原有 Lamé 常数和应力、切线公式。`NeoHookeanRuntime` 准备剪切模量和体积模量，沿用原有可压缩等容分解的能量、应力和切线，按当前单元的轴顺序返回计算结果。独立使用材料时先调用模型的 `build_runtimes()`，再通过 `material.get_runtime()` 求值。参考点通过 `ReferencePointRuntime` 准备并查询坐标，`CoupleRuntime` 独立完成刚性运动和力、切线映射。所有复制保留设计变量的自动微分关系。

### 2.3 Assembly 与实例

[`AssemblyDefinition`](../src/include/assembly/assembly.h) 按名称保存实例、载荷定义、参考点、约束定义和边界定义。`InstanceDefinition::m_part` 直接使用 `std::shared_ptr<Part>` 持有源 Part，平移和旋转决定参考网格在装配中的位置；同一个 Part 可以被多个实例使用。模型通过 `instance.get_part()` 查询源 Part；其运行态通过 `instance.get_runtime()` 取得。装配中的 `AssemblyRuntime::get_instance()` 直接返回 `InstanceRuntime`，由它通过 `get_part_runtime()` 保留参考计算快照。

装配成员按以下方式保存输入：

| 成员 | Definition | Parameters |
| --- | --- | --- |
| 实例 | `InstanceDefinition` | `InstanceParameters` |
| 参考点 | `ReferencePointDefinition` | `ReferencePointParameters` |
| 约束 | 具体 `ConstraintDefinition` | 对应的具体参数结构体，当前 Couple 使用 `EmptyParameters` |
| 边界条件 | 具体 `BoundaryDefinition` | 对应的具体参数结构体，当前零位移边界使用 `EmptyParameters` |
| 载荷 | 具体 `LoadDefinition` | 由 `WorkCondition` 按载荷名称提供 |

实例、参考点、载荷、约束和边界在三层中沿用同一注册名。比如名为 `pressure` 的载荷，在 `AssemblyDefinition::m_loads` 中保存定义，在 `Assembly::m_loads` 中保存 CPU 模型，在设备的 `AssemblyRuntime::m_loads_runtimes` 中保存运行态。约束运行态同样按名称持有，另用有序引用记录自由度依赖决定的执行顺序。

所有装配成员统一通过 `std::unique_ptr<const ...>` 持有定义和参数记录：实例与参考点使用具体指针类型，载荷、约束和边界使用对应的基类指针。配置独占这些输入，指针均须有效；参数为空的组件显式登记 `EmptyParameters`。Assembly 在构造时初始化 CPU 模型，持有实例、参考点、载荷、约束及边界对象。载荷、约束和边界定义通过 `create_component` 选择具体模型。准备设备时，Assembly 调用各子模型的 `build_runtimes`，将结果链接到本设备的 AssemblyRuntime。载荷参数沿工况加载路径更新。

`AssemblyDefinition` 采用移动语义。调用 `FEAController(std::move(definition))` 构建控制器，实例通过直接持有的 Part 引用保活源模型；第二个可选参数接收由 Assembly 持有的命名 Part 注册表，其中也可以包含尚未实例化的 Part。

Assembly 按名称提供六个子对象查询：`get_part`、`get_instance`、`get_reference_point`、`get_load`、`get_constraint` 和 `get_boundary`。每个查询返回对应模型的引用，可通过模型接口修改参数。名称不存在时抛出 `std::out_of_range`。Assembly 保存装配定义和运行态，实例以直接引用关联 Part。改变装配拓扑时，通过新定义构造另一个 Assembly。`get_definition()` 返回的只读引用在该 Assembly 的生命周期内有效。

通过 `controller.get_assembly().get_runtime()` 取得装配运行态。Assembly 构造时保存模型定义并初始化 CPU 组件。求解器根据工作线程配置准备设备 Runtime；也可以通过可写 Assembly 的 `get_runtime(device)` 提前准备指定设备。只读查询访问已准备的设备，`assembly.build_runtimes(devices)` 为新作业重建运行态。AssemblyRuntime 借用所属模型；调用方在每次重建后重新查询运行态。

## 3. 运行态与自由度

### 3.1 构建和更新

Solver 在每次求解开始时将工作线程的完整设备列表传给 `assembly.build_runtimes(devices)`。Assembly 先释放自身及子模型持有的上一轮全部设备缓存。Assembly 将设备别名解析为实际设备，在启动工作线程前为每个不同设备完成以下构建。

1. Assembly 为命名 Part 建立 PartRuntime，包括尚未放置的 Part。Part 将目标设备的参考节点传给各单元块和面单元。实体块取得材料模型构造的本构 Runtime，再构造自身的积分几何。
2. Instance 请求所引用 Part 的同设备快照，并构造实例姿态。多个实例引用同一个 Part 时共享快照。Assembly 为实例和参考点分配完整坐标区间。
3. 各载荷、约束和边界模型利用该设备的实例、参考点和编号构造 Runtime。AssemblyRuntime 按名称保存各子对象的 `shared_ptr`，根据约束依赖顺序和边界条件完成自由度编号。
4. 同设备的工作线程共享几何和编号，每个线程持有独立的载荷工况状态。灵敏度只在目标工况的求解设备上重建带计算图的树，完成后恢复数值快照。

组件的设备表和父 Runtime 指向同一份子 Runtime。构建成功后，Assembly 和各子模型只登记本轮作业使用的设备。设备列表默认是 `{torch::kCPU}`。构建中途失败会清理本轮已登记的部分结果。外部通过共享指针单独持有的快照按自身生命周期释放。

Runtime 按数据依赖归属。Part 参考单元与面数据由 Part 持有并只读共享；同一 Part 在不同 Instance 下使用时，姿态和全局自由度偏移分别维护，放置后的节点坐标按需计算。不同运行代保留各自的 PartRuntime 引用，源模型更新后通过 AssemblyRuntime 更新流程接入新的计算数据。

Assembly 通过 Part 注册表保活命名源模型，InstanceDefinition 通过直接的共享引用保活所关联的 Part。Assembly 独占 AssemblyRuntime，运行态通过 `get_assembly()` 读取所属 Assembly 的当前模型定义和命名 Part。Controller 销毁时先释放 Solver，再释放 Assembly。Assembly 依次释放运行态、装配定义和 Part 注册表。参数在构造和设置时执行 `clone()`，隔离外部输入存储；内部 Runtime 可以只读复用本组件参数或其派生数据。模型输入的修改通过更新流程同步至相关 Runtime，几何设计参与的映射雅可比、梯度和积分权重保持可微关系。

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
| 运行时曲面连接矩阵 | 按单元标签与局部面号提取，`[face, node]`，`int64`，面类型为 T3、Q4、T6 或 Q8，原有节点顺序决定方向 |
| GC / RGC | 一维 `float64` 向量，位于运行态指定的 device |
| 等参映射雅可比 | `[element, quadrature, 3, 3]` |
| 参考形函数梯度 | `[element, quadrature, node, 3]` |
| 参考体积积分权重 | `[element, quadrature]` |
| 变形梯度 | `[element, quadrature, 3, 3]` |
| COO 切线 | 索引 `[2, nnz]`，数值 `[nnz]` |

查询接口按各自契约交付引用或结果 Tensor。`const` 引用表达只读借用，副本隔离由显式的数据复制保证。参数查询统一通过结构体的按字段 `clone()` 交付独立副本，保留计算图；其他查询接口在声明中明确存储和有效期约定。

## 4. 从组件计算到全局组装

[`EnergyProvider`](../src/include/energy_provider.h) 统一实例和载荷的计算接口：给定完整位移，返回势能、局部力贡献，或同一状态下的力与一致切线。

实例在各积分点计算变形梯度，调用材料本构，再积分得到内力和切线。载荷计算外力及其随位移变化的切线。AssemblyRuntime 汇总各组件贡献，采用以下符号约定：

```text
总势能 Π = 应变能 − 外载势
平衡残差 R = 内力 − 外力
切线 K = ∂R / ∂GC
```

完整坐标接口 `assemble_rgc_force()` 和 `assemble_rgc_system()` 提供完整残差及切线，支持反力等后处理。独立坐标接口 `assemble_gc_force()` 和 `assemble_gc_system()` 将约束贡献逆序映射至独立分量，形成求解系统。

`ForceContribution` 保存带全局索引的力项；`ForceAndTangent` 进一步保存 COO 切线项；`System` 表示全局组装结果。稀疏矩阵构造时合并重复条目。

## 5. 工况与静力求解

`FEAController` 通过 `unique_ptr<StaticImplicitSolver>` 持有当前求解器。构造 Controller 时可以传入 `StaticOptions`，后续通过 `get_solver()` 配置工况，或通过 `set_solver()` 转交新的求解器。求解器借用引用在替换或 Controller 销毁前有效。

`controller.solve(gc0)` 将 Assembly 交给当前求解器。求解器按工作设备去重，从模型参数构造各设备的装配与单元运行态，然后按工况树调度线程；`controller.get_sensitivity(name, design, apply_design, objective)` 使用该工况求解设备的运行态调用伴随入口。目标函数接收 `const AssemblyRuntime &` 和独立位移 Tensor。Controller 管理所有权和调用关系，Newton、增量控制和伴随计算沿用求解器已有实现。每次求解保留最新工况状态，求解入口在关闭梯度记录后从当前模型参数准备 Runtime。

[`StaticImplicitSolver`](../src/include/solver/static/solver.h) 通过 `add_step()` 注册步骤。第一步从根状态开始，后续步骤默认延续前一步，也可以指定一个已注册步骤作为父步骤，形成分支加载路径。

每个 `WorkCondition` 提供全部已注册载荷的绝对目标参数结构体。`AssemblyRuntime::apply(parent, target, alpha)` 根据父工况与目标工况准备当前参数，再通过载荷 Runtime 的 `set_work_condition(load_parameters)` 准备当前计算值；载荷组件的模型 Parameters 保持原值。各载荷类型负责自己的插值规则，`alpha` 表示父状态到目标状态的绝对进度。各 Tensor 字段沿用原有加载和插值算法。

一次求解包含：

1. 从父步骤的收敛 GC 或根初始猜测出发。
2. 尝试一个加载增量，执行 Newton 平衡迭代与势能回溯线搜索。
3. 接受成功增量并增长步长；失败时缩小增量重试。
4. 保存接受状态与加载进度，到达目标后标记收敛。

结果按步骤注册顺序返回。每个工况通过 `solver.get_step(name).m_result` 保存本步的位移、收敛状态、加载进度和线性求解后端。达到目标时，`m_gc` 提供收敛位移；提前停止时，`m_result` 保留最后接受的增量，后代步骤标记为跳过。

`SparseSolver` 负责稀疏线性系统求解与分解复用，提供自动直接求解选择、PARDISO、Eigen SparseLU 和 CG。静力求解流程与具体线性求解后端分开组织。

### 工作线程与工况调度

`StaticOptions::m_worker_devices` 的每一项对应一个工作线程。例如 `{torch::Device("cpu"), torch::Device("cpu"), torch::Device("cuda:0")}` 分配两个 CPU 线程和一个 GPU 线程。空列表在 CPU 上由调用线程执行。

每次求解先按设备去重并准备 Runtime，再由空闲线程领取就绪工况。父工况的收敛位移作为子工况的初值，跨设备时将位移传到目标设备。同设备线程共享 Part、曲面、材料、装配编号和约束，只独立持有载荷状态与 Newton 迭代数据。并行 CUDA 线程各自使用计算流，发布父工况位移前等待该流完成。父工况失败时跳过其后代，其他分支继续求解。

结果按注册顺序返回，位移保存在 CPU 上。后处理可用 `assembly.get_runtime(result.m_execution_device)` 取得计算几何，并将位移送到对应设备。每个设备在求解结束时恢复该设备上注册顺序最后一个实际执行工况的载荷。灵敏度在 `solve()` 完成后调用，使用目标工况的设备、载荷与位移重建计算图。

### 模型与 Runtime 的设备边界

模型输入固定保存在 CPU，Parameters 的构造、设置和查询均保存独立的 CPU Tensor，保留对原始设计输入的自动微分关系。Definition 继续使用基础类型与 STL 数据结构。模型更新由 CPU 输入准备 Runtime 的设备副本。

设备选择在 AssemblyRuntime 创建时生效，`cuda` 等默认设备别名解析为当前实际设备。该 Runtime 下的 Part、单元、材料、曲面、实例、参考点、索引与载荷计算值使用同一设备。PartRuntime 仅保存参考坐标与所属计算组件的设备数据。静力求解与灵敏度使用该运行态的坐标布局，原有数值算法保持不变。

## 6. 设计变量与伴随灵敏度

组件参数结构体中的 Tensor 字段 `p` 是连续模型输入和灵敏度求导的统一入口。几何、材料和放置通过 `set_parameters()` 保存输入，再按依赖关系刷新 Runtime；工况中的载荷输入经插值后直接更新载荷 Runtime。数值求值使用 Runtime 副本，参数复制和缓存构建保留自动微分关系，Newton 迭代在关闭梯度记录的环境中计算平衡位移。

Controller 的 `get_sensitivity(step_name, design, apply_design, objective)` 先恢复指定工况，在收敛位移处分解刚度矩阵 K。随后求解器复制设计值与位移并开启梯度，调用 `apply_design(design)` 将设计量写入模型参数，再更新 Runtime。目标函数接收 Runtime 和 GC，返回依赖 GC 的标量 J。

沿用旧版伴随计算，令 R 为平衡残差，p 为设计量。目标函数的第一次反传给出直接项和位移偏导，第二次反传计算残差对设计量的贡献。

```text
K W = −∂J/∂gc
dJ/dp = ∂J/∂p + Wᵀ ∂R/∂p
```

每次灵敏度调用结束后释放刚度分解，以普通设计值恢复模型和当前工况。调用方可以直接传入 CPU 参数查询返回的 Tensor。

若优化器使用独立设计变量 `x`，则通过可微映射 `p(x)` 构造组件参数，并沿参数与 Runtime 的计算图取得 `dJ/dx`。参数字段统一为 Tensor 和统一更新入口属于数据组织调整，伴随方程及求导方法沿用旧实现。

运行态保存当前应用的载荷。`solve()` 结束时各设备对应本设备最后登记且实际执行的步骤，`get_sensitivity()` 会应用指定工况的完整目标载荷。针对某一步进行后处理时，应同时使用该步 GC 和对应载荷状态。

## 7. 代码布局与当前实现范围

| 路径 | 内容 |
| --- | --- |
| `src/include/controller.h`、`src/kernel/controller.cpp` | 模型、运行态和求解器的生命周期管理及求解入口 |
| `src/include/component.h`、`src/include/energy_provider.h` | Part 与 Assembly 共用的组件协议、参数与运行态模板、能量贡献接口 |
| `src/include/part/`、`src/kernel/part/` | Part 定义、几何参数、共享参考单元与面数据 |
| `src/include/assembly/`、`src/kernel/assembly/` | Assembly、AssemblyRuntime、实例、参考点及装配条件 |
| `part/elements/dimension3/` | 三维实体单元及积分规则 |
| `part/elements/materials/` | 本构接口与具体材料 |
| `assembly/loads/`、`assembly/constraints/`、`assembly/boundarys/` | 载荷、运动学约束与边界条件 |
| `src/include/solver/`、`src/kernel/solver/` | 稀疏线性求解与静力求解 |
| `example/kernel/` | 直接调用内核的完整算例 |
| `tests/cpp/` | 单元积分、耦合、组装、工况分支与灵敏度验证 |

`part/`、`assembly/` 和 `solver/` 分别位于头文件和实现目录下，具体类型采用配对的同名头文件与源文件。共用协议位于 `src/include/`，其中能量贡献的非内联实现位于 `src/kernel/energy_provider.cpp`。

当前 CMake 构建 C++20 静态库 `torchfea_kernel`，依赖外部 LibTorch。已接入 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，`LinearElastic` 和 `NeoHookean` 材料、随动压力、参考点刚性耦合，以及节点和参考点的零位移边界。当前 `LinearElastic` 采用 Green–Lagrange 应变的 St. Venant–Kirchhoff 能量形式。

现有 CTest 包含 `solid_elements`、`surfaces`、`couple`、`static_kernel`、`component_parameters`、`neo_hookean` 和 `inp` 七组验证，覆盖积分体积、形函数梯度、有限转动耦合、能量与力的一致性、切线差分、分支步骤，以及材料和几何设计的伴随差分对照。曲面验证覆盖六种实体单元的原有面节点顺序、跨单元块的标签选择、T3 / T6 / Q4 / Q8 压力积分及其几何和载荷参数梯度，并与重构前的行列式积分结果对照；进一步验证同一 Part 跨实例共享参考面、不同实例的放置和索引独立，以及几何与选择更新后的快照隔离。参数与运行态验证覆盖输入和查询副本隔离、原始 Tensor 的梯度回传、单元块共享所有权、实例直接引用 Part 的生命周期，以及同一 Part 的多实例共享计算快照。旋转实例的力和切线分别与能量自动微分和差分对照；不同 Controller 的运行代保留各自的快照，并验证每次求解前清理旧设备树并重新取得 AssemblyRuntime，以及 Assembly 独立构造、更新、求解和销毁时的生命周期；独立单元 Runtime 在源单元与材料模型销毁后仍可计算能量、力、切线和参数梯度。

旧面表的核对记录：`C3D15` 第一面使用 `{0, 2, 1, 6, 7, 8}`。对于角点为 `(0,0,±1)`、`(1,0,±1)`、`(0,1,±1)`、中间节点取边中点且整体平移 `(2,2,2)` 的参考楔体，旧面表得到的封闭面体积积分为 `11/9`，几何体积为 `1`。本次迁移保留旧表及其数值结果，这处节点顺序另行核对。

扩展具体单元时提供自然坐标积分规则；扩展材料时提供能量、应力、切线和运行参数构建；扩展载荷时提供目标定义、参数插值与能量响应；扩展约束时提供自由度依赖、运动学重建及力与切线映射。

## 8. 下一步编码的讨论点

### 原 C3D4 算例所需能力

重构前的压力算例使用 `final_model` 一个 Part，包含 20,723 个节点和 94,240 个 C3D4 单元。底面节点固定，顶面节点刚性耦合至 `(0, 0, 80)` 的参考点，内表面压力为 `0.06`。材料采用可压缩 NeoHookean，INP 中的参数为 `C10 = 0.225`、`D1 = 0.444444`。目标为参考点绕 y 轴的转角，设计变量为该 Part 的全部节点坐标。

| 环节 | 当前实现 | 接续工作 |
| --- | --- | --- |
| INP 与模型转换 | Part 与 Assembly 的支持组件已接入导入和导出，包括集合、Abaqus 曲面、材料分区、实例姿态和装配条件；材料支持 LinearElastic 与 NeoHookean，Solver 及工况由调用方配置 | 随内核组件扩展材料与载荷映射 |
| 装配与静力求解 | 从 INP 导入原网格、NeoHookean、压力定义、底部固定与顶部参考点耦合，再由调用方配置静力求解器与工况，完整 CPU 算例已收敛 | 后续扩大不同设备与更多载荷的验证范围 |
| 形状灵敏度 | 通过参考点全坐标切片取得绕 y 轴转角，原算例全部节点的 `[20723,3]` 梯度已导出 | 后续扩展多目标与多工况后处理入口 |
| 结果读取与后处理 | StaticResult 保存当前内存中的 reduced coordinates、收敛状态和载荷进度；Runtime 提供全位移重建和残差组装 | 提供具名工况结果查询、对应载荷状态恢复、实例节点结果和积分点物理量查询 |
| 保存与继续计算 | 原持久化模块尚待迁移 | 迁移模型及结果保存读取、模型标识和恢复求解流程 |
| 对外调用 | 当前 CMake 构建原生内核 | 按当前接口迁移 C API、C++ 包装和 Python ctypes；同步打包配置 |

原算例的 CPU float64 运行结果为：压力 `0.06`，载荷因子 `1`，参考点绕 y 轴转角约 `1.67711225 rad`。节点位移和全部坐标灵敏度输出至构建目录中的 `example/pressure/`。NeoHookean 的应力与能量自动微分、本构切线与应力差分，以及导入的小型模型的参考点转角灵敏度与坐标差分均纳入 CTest；原模型梯度全部有限，刚体平移和一致缩放方向上的导数接近零。INP 使用范围与接口见 [INP 文档](INP.md)。

使用本地保留的重构前可执行文件运行同一份 INP，得到转角 `1.67711229366 rad`；新版本为 `1.67711224995 rad`，绝对差约 `4.37e-8 rad`。逐节点核对全部坐标梯度，最大绝对差约 `8.09e-11`，相对二范数差约 `1.97e-8`。对照文件保存在构建目录，作为本次迁移的数值核对记录。

参考点的完整坐标顺序为平移 `x/y/z`、旋转 `x/y/z`，绕 y 轴的分量位于该参考点切片的偏移 `4`。算例通过 `get_rgc_slice()` 和 `gc_to_rgc()` 取得目标分量；这样边界与约束改变独立自由度排列时，目标仍指向同一物理量。工况后处理读取反力或能量前，需要通过 `apply()` 设置对应工况的载荷状态。

### 接口与扩展议题

下面的议题沿用当前职责划分，讨论结果可以直接转成接口和实现任务。

| 议题 | 当前基础 | 需要确定的决策 |
| --- | --- | --- |
| 三部分组件的扩展 | TypedComponent 统一持有 Definition / Parameters / Runtime；Parameters 的数据成员全部是 Tensor，现有组件已接入 | 后续新增组件的字段和更新依赖 |
| 参数与工况组织 | 组件使用具名 Tensor 字段接收连续输入，工况按载荷名称提供目标参数结构体 | 工况更新和模型更新的范围；新增字段的形状与广播规则 |
| 更新与所有权契约 | 参数构造、设置与查询统一使用 `clone()`；组件持有局部 Runtime，AssemblyRuntime 组织全局运行数据 | 参数修改如何统一进入缓存刷新与版本更新流程；其他输入和查询的存储及有效期约定 |
| 工况结果与后处理 | 结果保存 GC 和进度，运行态保存当前载荷 | 如何统一取得某一步的几何、位移、反力和积分点结果，并应用对应工况状态 |
| 公共接口命名 | 属性查询采用 `get_` / `set_`，模型通过 `build_runtimes` 构造设备快照，载荷通过 `set_work_condition` 接受工况值 | 新增接口保持相同的属性与计算动作命名 |
| 文档与构建入口 | 当前内核由根 CMake 构建，README 和打包配置仍保留旧版内容 | 同步当前架构、编码规范和构建入口，并确定后续包装与发布的范围 |

编码细节沿用 [C++ 编码规范](CODING_RULES.md)：类型使用大驼峰，函数与文件使用蛇形，形参加 `p_`，成员加 `m_`，显式使用 `this->`；接口注释说明 Tensor 形状、索引、所有权和计算图关系。

INP 通过 `FeaInp` 的 `from_controller`、`to_controller`、`from_inp` 和 `to_inp` 四个入口完成文档与模型转换。导入创建 Part 和 Assembly，恢复实例、参考点、集合、曲面、边界、约束和载荷定义；Controller 自带的 Solver 由调用方配置，工况目标通过原生接口提供。导出读取模型输入和已配置的静力工况。具体映射见 [INP 接口](INP.md)。
