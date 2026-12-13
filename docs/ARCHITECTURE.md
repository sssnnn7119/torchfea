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
    D --> I[AssemblyDefinition：根定义]
    D --> A[AssemblyRuntime：装配运行态]
    P -. 输入 .-> A
    I -. 输入 .-> A
    W[WorkCondition：工况目标] --> S
    A <--> S
    S --> R[StaticResult：接受状态]
    C --> G[StaticSensitivityAnalyzer：静力灵敏度分析]
    R --> G
    W --> G
```

| 对象 | 职责 | 主要数据 |
| --- | --- | --- |
| `FEAController` | 管理整棵模型的生命周期 | Assembly、静力 Solver、静力灵敏度分析器 |
| `Part` | 描述共享参考网格 | 节点坐标、单元块、材料、节点集、曲面 |
| `Assembly` | 构建并持有装配组件 | 根定义的只读共享指针、子本体注册表、按设备索引的 AssemblyRuntime |
| 组件 `Runtime` | 保存所属组件的运行缓存 | 几何映射、积分数据、已解析目标、自由度索引 |
| `AssemblyRuntime` | 建立并协调计算运行态 | 组件运行对象、全局自由度布局、约束执行顺序、组装数据 |
| `WorkCondition` | 描述一个求解步骤的目标 | 工况名、各载荷的绝对目标参数 |
| `StaticImplicitSolver` | 管理步骤关系和求解过程 | 线程设备、就绪工况、父子关系、计算结果 |
| `StaticSensitivityAnalyzer` | 计算载荷 Jacobian 和标量目标的设计梯度 | 工况快照、载荷参数、伴随方程、计算图 |
| `StaticResult` | 保存某一步的接受状态 | 目标工况快照、GC、是否收敛、加载进度、线性求解后端和执行设备 |

`FEAController` 持有装配本体的共享指针。Assembly 保活根定义，定义树为子本体提供稳定地址。Solver 按工作设备向 Assembly 请求运行态。

## 2. 模型如何表达

### 2.1 组件的共同协议

每个具体组件都有四个具名类型。以刚性耦合为例，分别是 `CoupleDefinition`、`CoupleParameters`、`CoupleRuntime` 和本体 `Couple`。

- Definition 保存拓扑、名称、子定义和初始参数。跨分支关联通过名称表示，例如实例引用的 Part 名、压力作用的实例名和曲面名。
- Parameters：保留具名参数结构体，每个数据成员均为 `torch::Tensor`。例如节点坐标 `m_nodes`、材料参数 `m_E` 与 `m_nu`、实例平移与旋转、压力值。没有连续输入的组件定义自己的参数类型并继承 `EmptyParameters`。
- `Runtime`：根据定义、参数和计算上下文准备数据，并独立执行所属组件的计算。运行数据包括等参映射雅可比、形函数梯度、积分权重和自由度索引；运行方法包括能量、力、切线、本构及运动学映射。
- 本体以只读共享指针保活定义，通过常量引用公开定义，按值保存工作参数。本体用 `m_definiition` 和 `m_parameters` 保存定义和参数，`m_runtimes` 按设备持有运行时共享指针。六种三维实体单元共用 `Element3D` 中的缓存管理逻辑，每个单元块各有一份设备表。

以压力为例，四条继承关系可以分别从类声明读取。装配通过 `std::shared_ptr<BaseLoad>` 持有不同类型的载荷。

| 类型 | 直接领域基类 |
| --- | --- |
| `Pressure` | `BaseLoad` |
| `PressureDefinition` | `LoadDefinition` |
| `PressureParameters` | `LoadParameters` |
| `PressureRuntime` | `BaseLoadRuntime` |

本体显式声明三个类型别名，三个记录各用 `Model` 指回本体。例如 `Pressure::Parameters` 和 `PressureRuntime::Model::Parameters` 都是 `PressureParameters`。

三层沿相同的所属关系展开。父定义通过 `std::shared_ptr<const D>` 共享只读子定义，复制注册表也会共享这些节点。父本体对所有直接子本体统一持有共享指针，包括材料、载荷、约束、边界和曲面。每个子本体用指向直接父本体类别的弱指针记录父节点，查询时调用 `get_parent().lock()`。材料、单元、面插值、载荷、约束和边界定义各自提供一个公共虚工厂 `create_component()`。具体定义直接覆写它并返回领域基类的共享指针，例如 `LinearElasticDefinition` 创建 `LinearElastic` 并返回 `std::shared_ptr<MaterialsBase>`。载荷的初始工作参数通过 `assembly.get_load(name).set_parameters(parameters)` 设置。父 Runtime 与子本体的设备表登记同一个子 Runtime。各 Runtime 的张量、索引和编号是本层的值成员。

在组件树中，只有直接父节点以 `shared_ptr` 持有子节点。向上及跨分支的链接均使用 `weak_ptr`。例如，AssemblyRuntime 持有 PartRuntime 和 InstanceRuntime，InstanceRuntime 弱引用 PartRuntime。PartRuntime 持有 SurfaceRuntime，后者持有各插值组的 BaseSurfaceRuntime。压力及接触载荷弱引用选中的插值组。使用弱引用时先调用 `lock()`，在本次操作期间保留返回的强引用。目标过期时明确报错，不从本体的设备表查找替代对象。

需要跨重建继续计算时，通过 `assembly.get_shared_runtime(device)` 保留整棵设备树。只保留一个实例或载荷不会延长其他分支的生命周期。组件自身的只读定义、工作参数及设备表仍由本体管理。

定义在对象构造时确定，通过 `get_definition()` 只读借用；参数通过 `get_parameters()`、`set_parameters()` 按字段复制存储。**只有 `Assembly::build_runtimes(devices)` 负责构建和刷新整棵 Runtime 树。** 修改任一组件的工作参数后，在同一个 Assembly 上重新构建，再查询对应设备的运行态。

除载荷外，每个组件定义按值保存其初始 Parameters。构造本体时调用 `detached()`，逐字段分离计算图并复制到独立 CPU 存储。显式 `set_parameters()` 和 `get_parameters()` 使用保留计算图的 `clone()`。灵敏度在本体上绑定设计参数并重建 Runtime。

每个参数字段分别约定形状、单位、默认值和广播规则。不同物理量保留独立的具名 Tensor，例如材料的 `m_E`、`m_nu`，实例的 `m_translation`、`m_rotation`。具有设计自由度的字段按需启用梯度，固定参数同样使用 Tensor；可选字段可以为未定义 Tensor，保持原有默认语义。名称、连接关系和离散选择归入 Definition。

[`Component`](../src/include/component.h) 声明查询和清理 Runtime 的公共接口。具体本体将快照登记到自己的设备表。模型类保存输入并提供 `get_runtime()`；Assembly 按设备创建运行态，先链接编号所需的轻量快照。此后，自由度编号和几何准备都沿这棵 Runtime 树执行，不再访问本体的设备表。Runtime 自行复制所需字段、准备设备数据并建立派生缓存。Runtime 负责声明完整自由度数量，计算能量、力、切线、本构和约束。`ComponentRuntime` 声明 `set_required_DoFs(mask)`，各运行态在编号时修改 CPU 上的独立自由度掩码。`set_parameters()` 保存新输入，显式刷新运行态后接入计算；模型参数查询仍返回独立副本。

每个 Runtime 通过 `get_device()` 报告自身计算设备。组件按 Runtime 报告的设备登记快照，`component.get_runtime(device)` 查询指定设备，省略参数时查询 CPU。Assembly 的无参入口查询 CPU Runtime。

`get_runtime(device)` 是普通虚函数。具体本体用协变返回类型公开自己的快照，例如 `Pressure &` 的查询返回 `PressureRuntime &`，只读查询返回 `const PressureRuntime &`。引用可借用至该设备下一次重建或本体销毁。跨重建或销毁保留快照时，使用 `get_shared_runtime(device)`。

`Component` 提供输入和设备快照访问协议。各组件通过具名父类型的弱指针提供父节点查询，具体本体管理自己的定义和工作参数。Assembly 调用各直属组件的私有 `create_runtime`，Part 创建单元和曲面运行态，实体单元创建所属材料的运行态。实例创建时由 Assembly 根据 Part 名称绑定弱引用。编号前由 Assembly 调用 `bind_assembly()`，为直属组件运行态绑定所属装配的弱引用。`ComponentRuntime` 提供运行态的自由度协议，`EnergyProvider` 继承它并描述能量、力和切线贡献。每个 Runtime 与所属模型类写在同一个头文件，非内联实现写在同一个源文件。

同一设备、同一构建中，多个实例引用同一 Part 时复用其运行态。不同单元块即使使用数值相同的材料定义，也各自拥有材料本体和工作参数。

### 2.2 Part、单元与材料

[`Part`](../src/include/part/part.h) 的拓扑与几何分别保存在：

| 数据 | 内容 |
| --- | --- |
| `PartDefinition::m_order` | `uint8_t`，默认 1。大于 1 时将支持的一次实体单元升为二次单元 |
| `PartDefinition::m_elements_def` | 按块名保存 `std::shared_ptr<const ElementDefinition>`，连接表使用局部节点编号 |
| `ElementDefinition::m_elems` | 零起始连接表，行号就是块内局部单元编号 |
| `ElementDefinition::m_materials_def` | 按名称保存的只读材料定义 |
| `ElementDefinition::m_material_element_indices` | 按材料名保存作用行号，省略时覆盖整个块 |
| `PartDefinition::m_node_sets` | 节点集名称及零起始的局部节点行号 |
| `PartDefinition::m_surfaces_def` | 按名称保存的 `SurfaceDefinition`，每组包含单元块名、局部行号列表和面号 |
| `PartParameters::m_nodes` | 用户提供的原始参考坐标 Tensor，形状 `[node, 3]`，保留几何设计变量的计算图 |
| `PartRuntime::m_nodes` | 求解使用的参考坐标，包含升阶生成的边中点 |

构造 Part 前设置 `part_def->m_order = 2`，或直接使用 `PartDefinition(PartParameters(nodes), 2)`。大于 1 的值都只升阶一次，支持 C3D4 → C3D10、C3D6 → C3D15、C3D8 → C3D20。已有二次单元和自定义单元保持原样。

Part 在解析曲面前对所有待升阶单元的无向边去重，按较小端点编号、较大端点编号的顺序为新中点编号。相邻单元共用中点，遇到已有二次单元的同一条边时沿用其中点。两个端点都属于同一个节点集时，中点也加入运行时的该节点集。块名、块内行号、材料分区和局部面号保持不变。

`Part::get_nodes()` 和 `get_parameters().m_nodes` 始终返回原始节点。只有用户调用 `set_parameters()` 才会更新本体参数。每次构建 PartRuntime 时，按当前端点坐标计算中点并追加到 `m_nodes`，梯度通过均值运算回传到原始节点。读取求解结果时用 `part.get_runtime(device).m_nodes` 对齐节点位移。INP 导出和 PartRuntime 构建共用 `Part::get_reference_mesh(device)` 计算节点和节点集。导出不创建 Runtime，写出完整二次网格，重新导入后其中的中点属于输入节点。

只检查网格或材料时，可以在 AssemblyDefinition 中注册一个未放置的 Part，沿用相同的构建流程。Controller 创建 Assembly 后立即调用 `assembly.bind_parents()`，由 Assembly 调用各子节点的 `bind_parent(owner)`。共享定义沿用原节点，栈上的定义由本体保存一份副本。Part 在构造时解析命名曲面并创建面单元，非法面号或无匹配单元的选择在此时报告。本体保活自己的定义，根节点的父指针为空。

每个内置实体单元在自己的头文件中声明具体定义，例如 `C3D4Definition`。自定义三维实体单元继承 `Element3D`，通过 `quadrature()` 提供形函数的自然坐标导数和积分权重，支持体力的单元还需提供形函数值，通过 `get_surface_nodes()` 提供面节点顺序。自定义积分规则可以保存在具体单元的定义中。点弹簧等其他类型的单元可直接继承 `BaseElement`。

下面用一个四节点单元构造模型。`nodes` 是形状为 `[4, 3]` 的参考坐标，`E`、`nu` 为标量 Tensor。

```cpp
C3D4Definition block(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}});
block.add_material(LinearElasticDefinition(LinearElasticParameters(E, nu)), "matrix");
PartDefinition part_def{PartParameters(nodes)};
part_def.add_element(std::move(block), "solid");
part_def.add_surface(SurfaceDefinition({{"solid", {0}, 2}}), "face");

AssemblyDefinition assembly_def;
assembly_def.add_part(std::move(part_def), "mesh");
assembly_def.add_instance(InstanceDefinition("mesh"), "mesh-1");
FEAController controller(std::move(assembly_def));

auto &assembly = controller.build_assembly();
auto &solid = dynamic_cast<C3D4 &>(assembly.get_part("mesh").get_element("solid"));
solid.get_material().set_parameters(LinearElasticParameters(E, nu));
assembly.build_runtimes();
```

对定义树使用 `add_*(definition, name)`。父定义接收具体类型的值并在内部保存共享指针。省略名称时，`_add` 在编译期从具体定义类名去除命名空间和 `Definition` 后缀，保留原有大小写。运行时从零开始选择可用编号，例如 `ReferencePointDefinition` 生成 `ReferencePoint_0`。自定义类沿用相同规则。显式名称重复会报错。只读查询使用 `get_elements()`、`get_materials()` 等接口。

实体单元允许先定义网格，再添加材料。调用 `block.add_material(material, "coating", std::vector<int64_t>{0, 3})` 可限制材料作用范围。每种材料按去重、升序排列的局部行号计算，重叠部分的能量、应力和切线相加。构建本体时检查所有单元行都有材料。多个材料须通过 `get_material(name)` 指定目标。

`part/surface` 下的 `SurfaceDefinition`、`SurfaceParameters`、`Surface` 和 `SurfaceRuntime` 表示一个命名曲面。每个 `SurfaceGroup` 选取一个单元块的一组行和一个局部面号，面号从零开始，`0` 对应 Abaqus 的 `S1`。不同块的第零行独立寻址。全局单元标签和单元集只在 INP 转换中使用。

Part 本体在升阶完成后跨块统计所有面的完整节点集合，忽略绕序。只出现一次的面按原有绕序生成 `part_extern`。该曲面与用户定义曲面共享相同的本体和运行态协议，每次构建重新提取，持久化定义中只保留引用它的名称。`get_triangle_mesh()` 以零件节点为索引，按面型分组返回三角形。

`Surface` 在单元升阶后按面节点顺序提取连接表，并按 T3、T6、Q4、Q8 分组。PartRuntime 按名称持有 SurfaceRuntime，后者持有各组的 `BaseSurfaceRuntime`。自由度编号后，各组准备形函数、积分权重、雅可比、面积因子、积分点、法向及局部自由度索引。压力和接触通过 `PartRuntime::get_surfaces(name)` 获取面组并保存弱引用。

每个设备上，同一 Part 的所有实例通过 `weak_ptr<const PartRuntime>` 访问同一个 PartRuntime。PartRuntime 的 `m_elements_runtime` 持有各单元块的运行态。材料或几何更新后，已经保留的快照继续使用原有单元和材料数据。

实例名由 Assembly 作为注册表的键管理。同一份 InstanceDefinition 可以用多个名称注册。Assembly 将每个实例的完整坐标区间写入对应的 InstanceRuntime。实例的旋转和平移按实例保存，参考节点副本保存在共享的 PartRuntime 中。`InstanceRuntime::get_nodes()` 按需将 Part 参考节点映射到装配坐标系，返回保留计算图的独立结果。`PressureRuntime` 保存 Part 面单元弱引用、该实例的放置快照与偏移，以及独立的当前压力 Tensor，在计算时将参考面映射到实例并读取 Runtime 压力。接触载荷复用 Part 参考面数据，并在各自的工作线程中根据当前位移筛选接触对。

`BaseElement` 是维度无关的模型接口，提供单元定义、边界拓扑和运行态准备入口；`BaseElementRuntime` 提供准备后的单元计算接口。各维度的单元类别分别持有自己的 Parameters 和 Runtime，对应 Runtime 实现该维度的运动学与积分计算。

`Element3D` 是六种内置实体单元的公共抽象基类，负责持有材料和绑定父子关系。以 C3D4 为例，四个类型的继承关系如下。

| 类别 | 继承关系 |
| --- | --- |
| 参数 | `ElementParameters` → `Element3DParameters` → `C3D4Parameters` |
| 定义 | `ElementDefinition` → `Element3DDefinition` → `C3D4Definition` |
| 运行时 | `BaseElementRuntime` → `Element3DRuntime` → `C3D4Runtime` |
| 本体 | `BaseElement` → `Element3D` → `C3D4` |

`Element3DRuntime` 接收单元定义、积分规则、参考节点、坐标偏移和材料运行时，统一执行三维等参映射、积分、本构调用及切线计算。曲面按节点数分组后分别创建 T3、T6、Q4、Q8 的具体 Definition、本体和 Runtime。

单元类型固定的节点数、面数、面节点顺序、形函数系数和积分表使用 `constexpr` 常量及 STL 数组，C3D20 的三维积分表生成循环在编译期完成。实体单元在积分点处的自然坐标导数，以及 T3 / T6 / Q4 / Q8 的形函数值与自然坐标导数，也由原有多项式在编译期求值并保存为固定表。面节点查询通过只读 `std::span` 借用静态数组；运行期将预计算表复制为共享的 Tensor 规则。Part 根据 PartParameters 将参考节点复制到运行设备，`Element3D::create_runtime()` 调用具体单元的 `_make_runtime(p_nodes)` 实例化对应的 Runtime，依次构建材料和单元能量项，绑定能量项的父引用，再将同一份快照登记到设备表并返回给 Part。`Element3D::clear_runtimes()` 统一清理本体、材料和能量项的设备表。单元和曲面只使用 Part 局部编号，创建时暂存节点张量句柄，保留自动微分关系。编号后，`PartRuntime::initialize()` 逐个调用子节点的无参 `initialize()` 计算积分几何。`InstanceRuntime` 将位移转入 Part 坐标系，调用共享单元 Runtime，再将力与切线转回装配坐标系并添加编号偏移，沿用旧实现的坐标变换。依赖模型节点坐标的雅可比、物理坐标梯度及体积或面积积分数据在运行期计算并保留设计灵敏度关系，原有等参映射、数值积分和本构计算公式继续沿用。

材料模型根据自身类型和参数构造对应的 Runtime，由材料 Runtime 提供应变能密度、第一类 Piola 应力 `P` 和一致本构切线。`LinearElasticRuntime` 准备弹性常数并独立完成本构计算，沿用原有 Lamé 常数和应力、切线公式。`NeoHookeanRuntime` 准备剪切模量和体积模量，沿用原有可压缩等容分解的能量、应力和切线，按当前单元的轴顺序返回计算结果。装配构建完成后，通过 `material.get_runtime(device)` 读取本构数据并求值。参考点通过 `ReferencePointRuntime` 准备并查询坐标，`CoupleRuntime` 独立完成刚性运动和力、切线映射。从工作参数构建 Runtime 时保留设计变量的自动微分关系。

### 2.3 Assembly 与实例

`AssemblyDefinition` 按名称保存 Part、实例、参考点、载荷、约束和边界定义。实例以 Part 名引用注册表中的网格。构造时 Assembly 校验 Part 名称，实例通过父 Assembly 按名称查询 Part 本体，运行时多个实例共享同一设备上的 PartRuntime。

装配成员按以下方式保存输入：

| 成员 | Definition | Parameters |
| --- | --- | --- |
| 实例 | `InstanceDefinition` | `InstanceParameters` |
| 参考点 | `ReferencePointDefinition` | `ReferencePointParameters` |
| 约束 | 具体 `ConstraintDefinition` | 对应的具体参数结构体，当前使用 `CoupleParameters` |
| 边界条件 | 具体 `BoundaryDefinition` | 对应的具体参数结构体，节点集和参考点分别使用 `BoundaryConditionParameters`、`BoundaryConditionRpParameters` |
| 载荷 | 具体 `LoadDefinition` | 由 `WorkCondition` 按载荷名称提供 |

实例、参考点、载荷、约束和边界在三层中沿用同一注册名。比如名为 `pressure` 的载荷，在 `AssemblyDefinition::m_loads_def` 中保存定义，在 `Assembly::m_loads` 中保存 CPU 模型，在设备的 `AssemblyRuntime::m_loads_runtime` 中保存运行态。约束运行态同样按名称持有，另用有序引用记录自由度依赖决定的执行顺序。

每个 Part 的本体以 `get_element(name)` 提供单元。实体单元以 `get_material()` 提供本块材料，两者都返回借用引用。设置材料参数时沿这条本体路径找到目标块。

`FEAController(std::move(assembly_def))` 接收完整的装配定义。未放置的 Part 也登记在 `m_parts_def` 中。独立使用时，调用 `assembly_def.create_component()` 直接取得 `std::shared_ptr<Assembly>`。

Assembly 按名称提供六个子对象查询：`get_part`、`get_instance`、`get_reference_point`、`get_load`、`get_constraint` 和 `get_boundary`。每个查询返回对应模型的引用，可通过模型接口修改参数。名称不存在时抛出 `std::out_of_range`。Assembly 保存装配定义和运行态，实例借助父节点按定义中的 Part 名查询网格。改变装配拓扑时，通过新定义构造另一个 Assembly。`get_definition()` 返回的只读引用在该 Assembly 的生命周期内有效。

求解后，通过 `controller.get_assembly().get_runtime(result.m_execution_device)` 取得工况对应的装配运行态。求解前可用 `controller.get_definition()` 查看或修改输入，需要单独检查本体时显式调用 `controller.build_assembly()`。Assembly 构造时保存模型定义并初始化 CPU 组件。`controller.initialize()` 和 `controller.solve()` 会按求解器的工作设备列表准备 Runtime。手动构建本体后，调用 `assembly.build_runtimes(devices)` 显式准备运行态。可写和只读的 `get_runtime(device)` 都只查设备表，设备未准备时抛出 `std::out_of_range`。`AssemblyRuntime` 不保存指向 Assembly 本体的引用。要在重建或销毁本体后继续计算，请提前用 `assembly.get_shared_runtime(device)` 保留快照。

### 载荷与相互作用

通过 `AssemblyDefinition::add_load` 注册作用对象。每个 `WorkCondition::m_load_parameters` 按同名键提供参数。下表按构造函数顺序列出字段，参数张量依次展平后就是载荷 Jacobian 的列顺序。完整用例见 [test_loads.cpp](../tests/cpp/test_loads.cpp)。

| 本体 | Definition 输入 | Parameters 输入 |
| --- | --- | --- |
| `Pressure` | 实例名、曲面名 | 压力 |
| `ConcentrateForce` | 参考点名 | 全局力向量，3 分量 |
| `Moment` | 参考点名 | 与旋转向量共轭的力矩，3 分量 |
| `BodyForce` | 实例名、单元块名 | 单位参考体积上的全局力，3 分量 |
| `PenaltyDof` | 对象名、零起始的局部 RGC 索引、可选对象类别 `auto` / `instance` / `rp` | 刚度、目标位移 |
| `SpringRpRp` | 两个参考点名 | 刚度、可选原长 |
| `SpringRpPoint` | 参考点名 | 刚度、固定端全局坐标、可选原长 |
| `SphericalJoint` | 两个参考点名 | 刚度、连接点全局坐标 |
| `SingleDoFJoint` | 两个参考点名 | 刚度、连接点全局坐标、局部自由方向，平移和旋转共 6 分量 |
| `Contact` | 两个实例名、对应的两个曲面名、搜索余量、分批大小 | 指数幅值、指数系数、法向点积过渡起点和终点、距离阈值、距离过渡比例 |
| `ContactSelf` | 实例名、曲面名、初始法向筛选下限与上限、初始搜索倍率、搜索余量、分批大小 | 同 `Contact`，默认法向点积过渡起点为 −0.8 |

```cpp
definition.add_load(torchfea::ConcentrateForceDefinition("tip"), "pull");
torchfea::WorkCondition step{"pull_step", {}};
step.m_load_parameters["pull"] = std::make_shared<torchfea::ConcentrateForceParameters>(
    torch::tensor({1., 0., 0.}, torch::kDouble));
```

压力、集中力、力矩和体力从父工况的绝对值线性插值，根工况从零开始。单自由度罚载荷在根工况保持目标值并按进度缩放刚度，后续步骤从父工况分别插值刚度和目标值。弹簧、关节和接触沿用 Python 的被动相互作用规则，在整个加载步骤使用本步的完整参数。固定边界在工况之间保持一致，`BoundaryCondition` 默认固定节点的三个平移分量，`BoundaryConditionRp` 默认固定参考点的全部六个分量。

- 体力在准备几何时积分各节点的形函数，合并共享节点。每次更新仅需将全局体力密度乘以这些权重。
- 两种弹簧省略原长时由参考几何推算，双参考点弹簧也接受旧版的负数标记。推算值只存于 Runtime，载荷 Jacobian 的末列对应运行时原长。
- 关节在第一个参考点的局部坐标系计算相对运动。球关节限制三个平移分量，单自由度关节保留指定的非零六维方向。两者都通过罚能贡献力和切线，`Couple` 继续通过坐标消元施加刚性耦合。
- 接触使用仓库内的 `thirdparty/ckdtree` 在 CPU 搜索面中点，随后在计算设备上按面组分批积分。自接触利用参考位置和法向排除初始邻接面，每个无序面组合只计一次。搜索与筛选不进入计算图，当前活动面上的力和切线支持自动微分。反向传播重算当前批次的中间量。

## 3. 运行态与自由度

### 3.1 构建和更新

`FEAController::initialize()` 和 `FEAController::solve()` 采用相同的五步构建顺序。直接使用 AssemblyDefinition 时对应的调用如下。

```cpp
auto assembly = assembly_def.create_component();
assembly->bind_parents();
assembly->build_runtimes(devices);
```

1. 创建本体树。Part 确定单元连接关系、面拓扑和共享边的编号。原始节点仍保存在 `PartParameters::m_nodes`。
2. 从根到叶绑定父节点弱引用。`FEAController::build_assembly()` 到这里返回，可在此时修改工作参数。
3. 创建轻量 Runtime。PartRuntime 将原始节点复制到目标设备，计算每条新增边的中点坐标并追加到 `m_nodes`。同一 Part 的所有 InstanceRuntime 通过弱引用读取这份完整节点表。单元和曲面的轻量 Runtime 提供连接表和积分规则，实体单元持有材料 Runtime。实例、参考点和载荷复制带计算图的工作参数，载荷、约束和边界保留只读目标定义。此时尚未求单元雅可比，也没有生成曲面积分数据。
4. 分配自由度。`AssemblyRuntime::_build_dofs()` 从各 Runtime 读取所需的完整坐标数，分配 RGC 区间，解析约束依赖和边界，建立 GC 映射并分配 RGC 缓冲区。
5. 初始化计算缓存。`AssemblyRuntime::initialize()` 按 Part、实例、参考点、载荷、约束、边界的顺序调用各子节点的 `initialize()`。此时编号已完成，可以计算积分几何、实例放置、参考点位置、载荷装配索引及耦合力臂。

`assembly->build_runtimes(devices)` 清空旧的设备表，解析设备别名，按请求顺序对每个不同的设备执行一次第 3 至第 5 步。不同设备分别保存各自的编号数据，并检查各组件的区间是否一致。全量重建根据新节点表重新编号，已保留的旧 Runtime 继续使用原有区间和缓冲区。

静力灵敏度分析在独立模型上完成第 1、2 步，调用 `apply_design` 写入带计算图的工作参数，再执行第 3 至第 5 步。升阶时中点坐标由两个端点的张量求均值，梯度沿端点回传到原始设计变量。

组件的设备表和父 Runtime 指向同一份子 Runtime。装配检查自定义组件返回的本体与运行态是否为空，并检查运行态设备与当前设备是否一致。组件在自身构建成功时登记快照，Assembly 在该设备完成几何准备后登记整棵树。设备列表默认是 `{torch::kCPU}`。若某个设备构建失败，异常直接传给调用方。此前完成的设备仍可使用，失败设备上已完成的组件也保留到下一次全量构建。外部通过共享指针单独持有的快照按自身生命周期释放。

Runtime 按数据依赖归属。PartRuntime 持有参考单元与面数据，供各实例只读共享。同一 Part 在不同 Instance 下使用时，姿态和全局自由度偏移分别维护，放置后的节点坐标按需计算。不同运行代保留各自的 PartRuntime 引用，源模型更新后由 Assembly 重建 Runtime。

控制器销毁时先释放 Solver，再释放它对 Assembly 的共享所有权。调用方锁定的父本体可继续使用本层定义和子本体，上一级销毁后，相应的弱指针过期。单独保留的组件 Runtime 快照按共享引用的生命周期释放。工作线程通过复制构造函数创建独立 AssemblyRuntime，共享已准备的几何，各自持有载荷状态和 RGC 缓冲区。禁止使用成员赋值共享这两份可写数据。

### 3.2 GC 与 RGC

每个 `AssemblyRuntime` 在构建时分配一条连续的一维 float64 Tensor 作为 RGC，长度等于所有组件声明的完整自由度数之和。它在本次运行态的整个生命周期内复用，初始值为零。重建或复制运行态时分配独立缓冲区。

1. AssemblyRuntime 按实例、参考点、载荷、约束、边界的顺序依次分配区间，同组内按 `std::map` 键顺序遍历。各组件的 Runtime 覆写无参的 `get_num_rgc_dofs() const` 来声明所需的 `uint64_t` 数量。`InstanceRuntime` 直接读取 `get_part_runtime()->m_nodes.numel()`，包含升阶中点的三个平移分量。参考点有三个平移和三个转动分量。其他内置组件默认声明零个，自定义组件可以声明额外自由度。
2. 只有组件 Runtime 保存半开区间 `[start, end)`。组件本体通过 `get_runtime(device)` 访问指定设备的区间。区间端点采用 LibTorch 的 `int64_t` 索引，分配前检查溢出。零长度区间的起止点相等。`assembly_runtime.get_rgc_slice(name)` 可按实例或参考点名称查询，其他组件通过对应类别访问，例如 `assembly_runtime.get_load(name).get_rgc_slice()`。
3. 全局布尔掩码初始全关。AssemblyRuntime 依次调用实例、参考点和载荷运行态的 `set_required_DoFs(mask)`，按需激活自己或其他组件的坐标。约束按依赖逆序关闭从属坐标并激活驱动坐标，边界最后关闭固定坐标。AssemblyRuntime 按 RGC 顺序提取保留的索引作为 GC 编号，并建立反向映射。`get_num_rgc_dofs()` 和 `get_num_gc_dofs()` 分别返回完整和独立自由度数。

`gc_to_rgc(gc)` 将 GC 写入 RGC，按依赖正序重建约束从属分量，再应用固定分量。数值装配直接复用缓冲区，外部返回值和求导所需的数据独立保存，后续装配不会覆盖它们。`get_rgc()` 返回最近一次计算的无梯度副本，可能对应试算点。读取某个收敛工况时应使用 `gc_to_rgc(result.m_gc)`。同一个 Runtime 的计算会更新其 RGC，并行求解时每个 worker 使用自己的 Runtime。

`ContactSelfRuntime`、`ContactRuntime` 和 `PressureRuntime` 按目标名称查询 InstanceRuntime。InstanceRuntime 在自己的 RGC 区间内，通过 PartRuntime 的曲面连接表激活节点平移分量。整个过程只读取运行态及其保存的只读拓扑，无需回查组件本体或等待接触搜索。

自定义载荷在私有的 `create_runtime(device)` 中创建并登记设备快照，同时传入只读目标定义和保留计算图的初始参数副本。全局区间和放置几何就绪后，`AssemblyRuntime` 遍历 `m_loads_runtime`，逐个调用 `load->initialize()`。各载荷 Runtime 直接解析目标，并用创建时的参数初始化计算值。载荷在编号或初始化时通过 `get_assembly_runtime()` 锁定当前装配，查询目标对象，再从目标的 `get_rgc_slice()` 读取区间。

所有内置载荷用 `BaseLoadRuntime::m_parameter_values` 保存当前工况的值。调用 `runtime.get_load(name).get_parameter_values()` 返回设备上的一维张量副本，保留计算图，顺序与载荷 Jacobian 的列一致。例如压力取 `runtime.get_load("p").get_parameter_values()[0]`。模型输入仍从 `PressureParameters::m_pressure` 读取，工况更新不会覆盖本体参数。

自定义约束在私有的 `create_runtime(device)` 中保存编号需要的只读定义。约束 Runtime 在 `get_num_rgc_dofs()` 中声明自身所需的坐标数。获得区间后，在 `build_dofs()` 中解析驱动坐标和从属坐标。坐标索引、依赖关系及几何缓存均由 Runtime 持有。需要参考位置时，覆写 `initialize()`。带独立坐标的示例见 [test_couple.cpp](../tests/cpp/test_couple.cpp)。

约束和边界都通过 `get_output_dofs()` 提供 CPU 上的完整坐标索引。编号结束后索引仍保留在 CPU，AssemblyRuntime 把合并后的固定掩码与坐标映射放到计算设备。当前边界条件表示指定分量固定为零。`Couple` 以参考点驱动节点的有限转动刚性运动，并在残差和切线中计入运动学映射的影响。

### 3.3 Tensor 约定

| 数据 | 形状与语义 |
| --- | --- |
| 参考节点 | `[node, 3]` |
| 运行时单元连接矩阵 | 由 STL 拓扑生成，`[element, node]`，`int64`，零起始局部节点索引 |
| 运行时曲面连接矩阵 | 按块名、局部行号与面号提取，`[face, node]`，`int64`，面类型为 T3、Q4、T6 或 Q8，原有节点顺序决定方向 |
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

`ForceContribution` 保存带索引的力项，`ForceAndTangent` 还保存 COO 切线项，`System` 表示全局组装结果。

准备几何时，`Element3DRuntime` 在每个实体单元块内按有序节点对去重，`PressureRuntime` 在同一载荷选中的全部曲面内去重。每个节点对对应一个按行展开的 `3×3` 切线块，`m_index_matrix_coalesce` 记录局部节点对到该块的映射。气压还按节点合并力项，`m_index_force_coalesce` 覆盖同一载荷的所有面型。不同载荷保持独立。

Newton 迭代只复用索引和映射。每次求值重新计算各项贡献，用 `index_add_` 累加到新建张量中，保留自动微分关系。实例对合并后的实体切线块执行 `R K Rᵀ` 并添加实例偏移。自定义实体单元向实例返回切线时也应将每个节点对的九个分量连续排列。跨单元块、载荷和约束的剩余重复项在构造求解器 CSR 时合并。

## 5. 工况与静力求解

`FEAController` 通过 `unique_ptr<StaticImplicitSolver>` 持有当前求解器。构造 Controller 时可以传入 `StaticOptions`，后续通过 `get_solver()` 配置工况，或通过 `set_solver()` 转交新的求解器。求解器借用引用在替换或 Controller 销毁前有效。

`controller.initialize()` 从 AssemblyDefinition 重建完整本体树，绑定父弱指针，按当前 Solver 的设备列表创建轻量 Runtime、分配自由度并准备几何，返回准备好的 `Assembly &`。初始化无需注册工况，也不会执行求解。

`controller.solve(gc0)` 每次调用 `build_assembly()` 创建并绑定新本体，再进入 `solver.solve(assembly, gc0)`。求解器按 `get_options().m_worker_devices` 重建各设备的运行态，随后执行整棵工况树。直接调用求解器时也走同一条路径，保留传入本体上的工作参数。同一次求解的各工况共享本次构建的设备几何。

跨次求解的修改写入 `controller.get_definition()`。例如，更新网格时可复制相应的 PartDefinition，设置新的 PartParameters，再替换注册表中的只读定义指针。本体上的 `set_parameters()` 只修改当前模型的工作参数。调用 `solve()`、`initialize()` 或 `build_assembly()` 后，重新取得 Assembly、Part 和 Runtime 的借用引用。灵敏度回调通过传入的分析用 Assembly 写入设计参数。

[`StaticImplicitSolver`](../src/include/solver/static/solver.h) 通过 `add_step()` 注册步骤。不传父工况时，每个步骤都是独立的根，从零载荷和本次求解的初始 GC 出发。显式指定已注册的父工况后，该步骤使用父工况的载荷和收敛位移作为起点。

每个 `WorkCondition` 提供全部已注册载荷的绝对目标参数结构体。`AssemblyRuntime::apply(parent, target, alpha)` 根据父工况与目标工况准备当前参数，再通过载荷 Runtime 的 `set_work_condition(load_parameters)` 准备当前计算值；载荷组件的模型 Parameters 保持原值。各载荷类型负责自己的插值规则，`alpha` 表示父状态到目标状态的绝对进度。各 Tensor 字段沿用原有加载和插值算法。

一次求解包含：

1. 从父步骤的收敛 GC 或根初始猜测出发。
2. 尝试一个加载增量，执行 Newton 平衡迭代与势能回溯线搜索。
3. 接受成功增量并增长步长；失败时缩小增量重试。
4. 保存接受状态与加载进度，到达目标后标记收敛。

结果按步骤注册顺序返回。`solver.get_step(name)` 查询输入工况，`solver.get_result(name)` 查询最近一次求解的具名结果，`solver.get_results()` 查询整棵工况树的结果。求解前结果列表为空。

`StaticResult::m_work_condition` 保存目标工况的独立快照。灵敏度分析使用该快照和收敛 GC。提前停止时，`m_gc` 保留最后接受的广义坐标，`m_factor` 表示从父工况到目标工况的加载进度。被跳过的后代仍有目标工况，`m_gc.defined()` 为假。没有自由度的已求解工况则有长度为零的 GC 张量。

### 模型和结果存档

```cpp
controller.save_model("model.tfea");
auto model = torchfea::FEAController::load_model("model.tfea", {torch::kCPU});
const auto results = model->solve();
results.front().save("root.tres");
const auto root = torchfea::StaticResult::load("root.tres");
```

- 模型文件保存 `AssemblyDefinition` 树、定义中的初始参数、求解选项、工况注册顺序和父子关系。升阶 Part 保存原始节点、连接表和 `m_order`，中间节点在构造运行态时重新生成。仅通过本体 `set_parameters()` 修改的临时值不会写回定义。
- 读取模型后，调用 `initialize()` 或 `solve()` 构造本体和 Runtime。省略设备列表时沿用文件中的配置。示例中显式指定 CPU，可以读取在 CUDA 上保存的模型。
- 每个结果文件保存一份 `StaticResult`，可单独读取。重建部分加载的状态时，对相同模型的运行态调用 `runtime.apply(parent, result.m_work_condition, result.m_factor)`，其中 `parent` 指向父工况的目标快照，根工况传 `nullptr`。将 `result.m_gc` 转到运行设备后即可组装力或重建全位移。
- 两类文件均为带类型和版本标识的 ZIP。张量保留形状和数据类型，读回时使用独立的 CPU 存储。存档不包含计算图、运行态缓存、矩阵分解或源码。
- 读取结果不会自动关联求解器或校验模型身份。在确认自由度布局一致后，可将 `root.m_gc` 传给 `model->solve()` 作为根工况初值。灵敏度分析依赖当前求解器和本体的求解记录。

#### 定义树的读写

`.tfea` 包含 `format`、`definition`、`solver` 和 `work_conditions` 四个成员。模型只读写 `TorchFEA.Model.3`，版本不匹配时直接报错。`.tres` 沿用原格式。

- [AssemblyDefinition](../src/kernel/assembly/assembly.cpp) 从根节点开始，按名称读写各类子定义。每个 Definition 的 `serialize` 和 `deserialize` 负责自身字段及子节点。六种三维实体单元复用 [Element3DDefinition](../src/kernel/part/elements/dimension3/element_3d.cpp) 的连接表、材料、分区和能量项布局。
- 同一集合允许多个具体类型时，[注册表](../src/include/serialization/definition.h) 用稳定的类型标签选择读写方法。内置类型在 [Registry 构造函数](../src/kernel/serialization/definition.cpp) 注册。可选模组在自己的源文件注册，内核无需引用模组头文件。遇到未注册的类型会停止读写并报告类型。
- 载荷的作用对象由 LoadDefinition 保存。各工况的载荷值由对应的 LoadParameters 读写。两者使用独立的注册表，允许共用同一标签，例如 `Pressure`。

### 静力迭代与回退

[`StaticImplicitSolver`](../src/kernel/solver/static/solver.cpp) 的单工况流程以 Python 提交 `1bd4599` 中的 `solver/static/solver.py` 为基准。每次尝试载荷增量时，`_solve_iteration` 都从上一次接受的位移开始，清零 Newton 方向、线搜索步长和两个独立的计数器。

`_solve_linear_equation` 按刚度对角项的绝对值开方做对称缩放，零缩放系数替换为 1。前一次线搜索的 `alpha < 0.1` 时，连续小步计数加一，否则清零。按表中顺序选择第一条满足的规则。

| 条件 | 线性求解方法 | CG 容差 | CG 迭代上限 |
| --- | --- | --- | --- |
| CPU、缩放后残差的最大绝对值小于 `1e-2`，或连续小步计数大于 5 | 直接法，求解后清零连续小步计数 | — | — |
| 连续小步计数为 1 至 5 | CG | `1e-5` | 3000 |
| 连续小步计数为 0 | CG | `1e-3` | 1200 |

第一次求解的 `alpha` 初值为 0，因此首次使用 CG 时采用 3000 次上限。CG 将 CSR 矩阵保留在计算设备上，以缩放后的上一轮 Newton 方向为初值，按残差平方范数与右端项平方范数之比判断收敛。达到上限后返回当前近似解，交给线搜索。直接法在 CPU 上执行，x86 优先使用 PARDISO，不可用或失败时回退到 Eigen SparseLU，其他架构使用 Eigen SparseLU。

`_line_search` 从 `alpha = 1` 开始。势能非有限、未满足充分下降条件或位移增量超过 `m_maximum_step_length` 时，步长减半。步长低于 `1e-12` 时退回本轮初始位移，残差超过容差则本次增量失败。对非零步长，另一个计数器 `low_alpha` 在 `alpha < 0.1` 时加一，否则减五且下限为零。计数超过 10 时放弃本次增量。

线搜索接受非零步长后，本轮更新前的残差最大绝对值和未缩放的 Newton 位移修正量最大绝对值都小于 `StaticOptions.m_tolerance` 时，当前载荷增量收敛。Python 对应选项为 `StaticOptions(tolerance=...)`，默认值为 `1e-5`。该选项独立于上表中的 CG 容差。

`_solve_with_cutback` 在失败时恢复最后接受的载荷和位移。默认将失败增量减半，成功后将增量放大至 1.5 倍，并限制在剩余加载范围内。一个工况内失败次数累计达到 12 次或当前失败增量已达到最小值 `1e-4` 时停止重试。

### 工作线程与工况调度

`StaticOptions::m_worker_devices` 的每一项对应一个工作线程。例如 `{torch::Device("cpu"), torch::Device("cpu"), torch::Device("cuda:0")}` 分配两个 CPU 线程和一个 GPU 线程。空列表在 CPU 上由调用线程执行。

`FEAController::solve` 与 `StaticImplicitSolver::solve` 可接收 `std::map<std::string, torch::Tensor>` 作为初始 GC。键只能是已登记的根工况名，未列出的根从零启动。传单个 Tensor 时所有根共用此初值。求解器在分派任务前检查名称、形状、float64 类型及有限性。初始位移不会改变加载路径，也不会写入模型定义。

每次求解先按设备去重并准备 Runtime。所有根工况立即就绪，就绪工况按注册顺序领取。空闲线程按进入等待队列的先后顺序领取工作，刚发布子工况的线程要排到已有等待者之后。父工况的收敛位移作为子工况的初值，跨设备时将位移传到目标设备。同设备线程共享 Part、曲面、材料、装配编号和约束，独立持有载荷状态、RGC 和 Newton 迭代数据。并行 CUDA 线程各自使用计算流，发布父工况位移前等待该流完成。父工况失败时跳过其后代，其他分支继续求解。

并行求解时，日志用 `[task=route_1_0.06kPa worker=3 device=cuda:0]` 标识工况。编号从 1 开始，对应设备列表中的位置。INFO 记录任务开始、父工况、结束和耗时，DEBUG 记录每次 Newton 迭代。求解结束时，`tasks` 是各线程实际尝试的任务数，`busy_s` 是计算任务及同步设备的累计墙钟秒数，`pool_s` 是线程池从启动到全部线程结束的墙钟秒数。`busy_s / pool_s` 反映线程有任务的时间比例，包含等待线性求解和设备同步的时间，不能直接当作硬件利用率。

结果按注册顺序返回，位移保存在 CPU 上。后处理可用 `assembly.get_runtime(result.m_execution_device)` 取得计算几何，并将位移送到对应设备。每个设备在求解结束时恢复该设备上注册顺序最后一个实际执行工况的载荷。灵敏度在 `solve()` 完成后调用，使用目标工况的设备、载荷与位移重建计算图。

### 模型与 Runtime 的设备边界

定义中的初始参数、本体工作参数、工况和已发布结果均存储于 CPU。初始工作参数逐字段 detach 并复制。显式设置参数和从参数构建设备运行态时保留自动微分关系。

设备选择在 AssemblyRuntime 创建时生效，`cuda` 等默认设备别名解析为当前实际设备。该 Runtime 下的 Part、单元、材料、曲面、实例、参考点、索引与载荷计算值使用同一设备。PartRuntime 仅保存参考坐标与所属计算组件的设备数据。静力求解与灵敏度使用该运行态的坐标布局，原有数值算法保持不变。

## 6. 设计变量与伴随灵敏度

组件参数结构体中的 Tensor 字段 `p` 是连续模型输入和灵敏度求导的统一入口。几何、材料和放置通过 `set_parameters()` 保存输入，再按依赖关系刷新 Runtime；工况中的载荷输入经插值后直接更新载荷 Runtime。数值求值使用 Runtime 副本，参数复制和缓存构建保留自动微分关系，Newton 迭代在关闭梯度记录的环境中计算平衡位移。

静力平衡收敛后，通过 `controller.get_sensitivity_analyzer()` 获取 [StaticSensitivityAnalyzer](../src/include/solver/static/sensitivity_analyzer.h)。所有入口均要求给出至少一个已收敛的工况名。不同分支可同时选取。重新初始化、替换求解器或重建已求解的设备 Runtime 后，需要重新求解。

| 方法 | 返回值 |
| --- | --- |
| `get_jacobian(steps, loads)` | 按工况名、载荷名索引的位移 Jacobian，形状为 `[n_gc, n_load_parameters]`。省略载荷名时计算全部载荷 |
| `get_sensitivity(steps, design, apply_design, objective)` | 联合标量目标对设计张量的总导数 |
| `get_jacobian_sensitivity(steps, loads, design, apply_design, objective)` | 联合目标允许依赖指定载荷的 Jacobian。载荷列表为空时仅计算普通灵敏度 |

分析器从本次求解的定义构造独立 Assembly。它将输入设计张量复制为可求导的 CPU 叶子，调用一次 `apply_design(assembly, design)`，再按所选工况的执行设备建立 Runtime。回调在传入的 Assembly 上设置几何、材料或放置参数，设计值须对应已求解的平衡点。若绕过 Controller 直接修改了工作参数，回调也要重现这些修改。

目标回调只执行一次。每个 `StaticSensitivityState` 提供本工况的 `m_runtime`、`m_gc` 和 `m_jacobian`。同设备工况共享几何，载荷各自独立。目标中的张量位于各自执行设备，跨设备组合时可将标量项转到 CPU。返回给调用方的导数均为脱离计算图的 CPU 张量。分析完成或回调抛异常后，分析器释放临时模型和稀疏分解，原有模型、载荷和收敛坐标保持不变。

以下示例以原始节点坐标为设计变量，联合两个工况的位移和压力响应。工况名、Part 名和载荷名按实际模型填写。

```cpp
const auto &analyzer = controller.get_sensitivity_analyzer();
const auto nodes = controller.get_assembly().get_part("mesh").get_parameters().m_nodes;
const auto apply_design = [](Assembly &p_model, const torch::Tensor &p_nodes)
{
    p_model.get_part("mesh").set_parameters(PartParameters(p_nodes));
};
const auto jacobians = analyzer.get_jacobian({"open", "close"}, {"pressure"});
const auto gradient = analyzer.get_jacobian_sensitivity(
    {"open", "close"}, {"pressure"}, nodes, apply_design, [](const auto &p_states)
    {
        const auto &open = p_states.at("open");
        const auto &close = p_states.at("close");
        return (close.m_gc.cpu() - open.m_gc.cpu()).square().sum()
             + close.m_jacobian.at("pressure").square().sum().cpu();
    });
```

### 伴随计算

[静力灵敏度实现](../src/kernel/solver/static/sensitivity_analyzer.cpp) 的步骤编号与旧版 Python `src/torchfea/solver/static/solver.py` 对应。以下记约化残差为 R，广义坐标为 GC，设计变量为 x，载荷参数为 p，切线为 K = ∂R/∂GC。内置静力单元与保守载荷沿用对称切线假设。

**载荷 Jacobian** 先施加目标工况，再按给定载荷顺序和各个载荷的参数顺序逐列计算残差的 Jacobian 向量积，得到 Rdp。随后复用或建立刚度分解，求解 `K * jacobian = -Rdp`，最后按载荷名切分各列。自定义载荷通过 `BaseLoadRuntime::enable_parameter_gradients()` 绑定独立的参数叶子。C++ 保留每个载荷自己的展平张量，逐列求导时直接选取对应分量，避免原地改写参数。

**普通灵敏度** 沿用 Python `get_sensitivity` 的步骤 0–7。先在各工况的数值平衡点施加载荷、分解 K。再为设计变量与 GC 开启梯度，调用 `apply_design` 并构建可微 Runtime。目标函数的第一次反传得到直接设计梯度与位移偏导 LdU。普通目标应依赖至少一个所选工况的 GC。逐工况求解 `K * W = -LdU`，对 `Wᵀ R` 进行第二次反传，将隐式响应累加到设计梯度。

**Jacobian 灵敏度** 沿用 Python `get_jacobian_sensitivity_multistep` 的步骤 0–9。先施加设计变量并构建可微 Runtime，再为各工况施加载荷、分解 K 并计算 Jacobian。将每一步的 GC 和 Jacobian 设置为独立叶子，联合目标只反传一次，得到 Ldx 和 Ldy。对每个工况分别执行以下计算。

```text
W0 = -solve(K, Ldx)
W1 = solve(K, Ldy[:, j])
GC_now = GC + jacobian[:, j] * (p_j - detach(p_j))
Kdp = dK(GC_now, p) / dp_j
wKdp += Kdp @ W1
obj_part_y -= d(W1ᵀ R(GC_now, p)) / dp_j
wKdpKinv = solve(K, wKdp)
obj_part_x = (W0 + wKdpKinv)ᵀ R
obj_total = obj_part_x + obj_part_y
```

按列计算时跳过 `sum(abs(Ldy[:, j])) < 1e-8` 的列。仅在 `sum(abs(wKdp)) > 1e-8` 时求解刚度修正项。Kdp 通过刚度 COO 系数的方向导数构造，残差项求导时保留计算图。逐工况反传 `obj_total`，直到最后一个工况才释放共享计算图。每个工况完成后释放自己的稀疏分解。

## 7. 代码布局与当前实现范围

| 路径 | 内容 |
| --- | --- |
| `src/include/controller.h`、`src/kernel/controller.cpp` | 模型、运行态和求解器的生命周期管理及求解入口 |
| `src/include/component.h`、`src/include/energy_provider.h` | Part 与 Assembly 共用的组件协议、参数与运行态基类、能量贡献接口 |
| `src/include/part/`、`src/kernel/part/` | Part 定义、几何参数、共享参考单元与面数据 |
| `src/include/assembly/`、`src/kernel/assembly/` | Assembly、AssemblyRuntime、实例、参考点及装配条件 |
| `part/elements/dimension3/` | 三维实体单元及积分规则 |
| `part/elements/materials/` | 本构接口与具体材料 |
| `assembly/loads/`、`assembly/constraints/`、`assembly/boundarys/` | 载荷、运动学约束与边界条件 |
| `src/include/solver/`、`src/kernel/solver/` | 稀疏线性求解、静力求解与静力灵敏度分析 |
| `src/include/serialization/`、`src/kernel/serialization/` | 模型定义、载荷参数和静力结果的存档读写 |
| `example/kernel/` | 直接调用内核的完整算例 |
| `tests/cpp/` | 单元积分、耦合、组装、工况分支与灵敏度验证 |

`part/`、`assembly/`、`solver/` 和 `serialization/` 分别位于头文件和实现目录下，具体类型采用配对的同名头文件与源文件。共用协议位于 `src/include/`，其中能量贡献的非内联实现位于 `src/kernel/energy_provider.cpp`。

当前 CMake 构建 C++20 静态库 `torchfea_kernel`，依赖外部 LibTorch。已接入 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，`LinearElastic` 和[七种超弹性材料](PYTHON.md#超弹性材料)、随动压力、参考点刚性耦合，以及节点和参考点的零位移边界。当前 `LinearElastic` 采用 Green–Lagrange 应变的 St. Venant–Kirchhoff 能量形式。

现有 CTest 包含 `solid_elements`、`surfaces`、`couple`、`static_kernel`、`component_parameters`、`neo_hookean`、`inp`、`archive` 和 `loads` 九组验证，覆盖积分体积、形函数梯度、有限转动耦合、能量与力的一致性、切线差分、分支步骤，以及材料和几何设计的伴随差分对照。曲面验证覆盖六种实体单元的原有面节点顺序、跨单元块的局部行选择、T3 / T6 / Q4 / Q8 压力积分及其几何和载荷参数梯度，并与重构前的行列式积分结果对照；进一步验证同一 Part 跨实例共享参考面、不同实例的放置和索引独立，以及几何与选择更新后的快照隔离。参数与运行态验证覆盖输入和查询副本隔离、原始 Tensor 的梯度回传、单元块共享所有权、子本体的父指针及定义生命周期，以及同一 Part 的多实例共享计算快照。旋转实例的力和切线分别与能量自动微分和差分对照；不同 Controller 的运行代保留各自的快照，并验证每次求解前清理旧设备树并重新取得 AssemblyRuntime，以及 Assembly 独立构造、更新、求解和销毁时的生命周期；独立单元 Runtime 在源单元与材料模型销毁后仍可计算能量、力、切线和参数梯度。

`C3D15` 第一面按角点 `0, 2, 1` 的绕序使用中点 `8, 7, 6`。标准楔体平移后的封闭面体积积分与三角网格有向体积均为 1。

扩展具体单元时提供自然坐标积分规则；扩展材料时提供能量、应力、切线和运行参数构建；扩展载荷时提供目标定义、参数插值与能量响应；扩展约束时提供自由度依赖、运动学重建及力与切线映射。

## 8. 下一步编码的讨论点

### 原 C3D4 算例所需能力

重构前的压力算例使用 `final_model` 一个 Part，包含 20,723 个节点和 94,240 个 C3D4 单元。底面节点固定，顶面节点刚性耦合至 `(0, 0, 80)` 的参考点，内表面压力为 `0.06`。材料采用可压缩 NeoHookean，INP 中的参数为 `C10 = 0.225`、`D1 = 0.444444`。目标为参考点绕 y 轴的转角，设计变量为该 Part 的全部节点坐标。

| 环节 | 当前实现 | 接续工作 |
| --- | --- | --- |
| INP 与模型转换 | Part 与 Assembly 的支持组件已接入导入和导出，包括集合、Abaqus 曲面、材料分区、实例姿态、固定边界、耦合、压力、参考点力与力矩、体力、罚载荷、弹簧、关节与接触。关节与接触的近似规则见 [INP 转换](INP.md)。材料支持线弹性和七种超弹性模型，Solver 及工况由调用方配置 | 随内核组件扩展材料与载荷映射 |
| 装配与静力求解 | 从 INP 导入原网格、NeoHookean、压力定义、底部固定与顶部参考点耦合，再由调用方配置静力求解器与工况，完整 CPU 算例已收敛 | 后续扩大不同设备与更多载荷的验证范围 |
| 形状灵敏度 | 通过参考点全坐标切片取得绕 y 轴转角，原算例全部节点的 `[20723,3]` 梯度已导出。支持多工况联合标量目标及载荷 Jacobian 灵敏度 | 扩展至其他载荷类型 |
| 结果读取与后处理 | 可按工况名查询 StaticResult，Runtime 提供全位移重建和残差组装 | 支持自动恢复载荷状态、实例节点结果和积分点物理量查询 |
| 保存与继续计算 | 模型和单步结果可独立读写，支持将已保存的 GC 用作初值 | 校验模型身份并自动恢复求解进度 |
| 对外调用 | [C API](CAPI.md) 通过动态库提供直接建模、INP 和模型读写、工况配置、静力求解、稀疏系统装配、结果查询及灵敏度回调。[Python ctypes 绑定](PYTHON.md) 提供对应的模型类、PyTorch 张量和类型提示。[纯 C 压力示例](../example/c/pressure_test.c) 和 [Python 压力示例](../example/python/pressure_test.py) 可与原生内核对照 | C++ 包装 |

原算例的 CPU float64 运行结果为：压力 `0.06`，载荷因子 `1`，参考点绕 y 轴转角约 `1.67711225 rad`。节点位移和全部坐标灵敏度输出至默认输出目录 `build/example/output/pressure_test/`。NeoHookean 的应力与能量自动微分、本构切线与应力差分，以及导入的小型模型的参考点转角灵敏度与坐标差分均纳入 CTest；原模型梯度全部有限，刚体平移和一致缩放方向上的导数接近零。INP 使用范围与接口见 [INP 文档](INP.md)。

使用本地保留的重构前可执行文件运行同一份 INP，得到转角 `1.67711229366 rad`；新版本为 `1.67711224995 rad`，绝对差约 `4.37e-8 rad`。逐节点核对全部坐标梯度，最大绝对差约 `8.09e-11`，相对二范数差约 `1.97e-8`。对照文件保存在构建目录，作为本次迁移的数值核对记录。

参考点的完整坐标顺序为平移 `x/y/z`、旋转 `x/y/z`，绕 y 轴的分量位于该参考点切片的偏移 `4`。算例通过 `get_rgc_slice()` 和 `gc_to_rgc()` 取得目标分量；这样边界与约束改变独立自由度排列时，目标仍指向同一物理量。工况后处理读取反力或能量前，需要通过 `apply()` 设置对应工况的载荷状态。

### 接口与扩展议题

[拓扑建模模组](TOPOLOGY.md) 说明可选 C++ 模组如何接入实体单元、按高斯点缩放材料响应，以及如何利用形函数二阶导数实现空单元惩罚。`WeightedMaterial` 复用材料协议，`FSkewPenalty` 通过独立的 `ElementEnergy` 协议参与装配。内核可以独立编译。

下面的议题沿用当前职责划分，讨论结果可以直接转成接口和实现任务。

| 议题 | 当前基础 | 需要确定的决策 |
| --- | --- | --- |
| 组件的扩展 | 组件本体借用 Definition、保存工作 Parameters，通过自身的 m_runtimes 与父运行态共享设备快照；Parameters 的数据成员全部是 Tensor，现有组件已接入 | 后续新增组件的字段和更新依赖 |
| 参数与工况组织 | 组件使用具名 Tensor 字段接收连续输入，工况按载荷名称提供目标参数结构体 | 工况更新和模型更新的范围；新增字段的形状与广播规则 |
| 更新与所有权契约 | 初始化使用 `detached()`，设置与查询使用 `clone()`；组件持有局部 Runtime，AssemblyRuntime 组织全局运行数据 | 参数修改如何统一进入缓存刷新与版本更新流程；其他输入和查询的存储及有效期约定 |
| 工况结果与后处理 | 结果保存工况快照、GC 和进度，运行态保存当前载荷 | 如何统一取得某一步的几何、位移、反力和积分点结果，并应用对应工况状态 |
| 公共接口命名 | 属性查询采用 `get_` / `set_`，仅 Assembly 公开 `build_runtimes` 构造设备快照，载荷通过 `set_work_condition` 接受工况值 | 新增接口保持相同的属性与计算动作命名 |
| 文档与构建入口 | 当前内核由根 CMake 构建，README 和打包配置仍保留旧版内容 | 同步当前架构、编码规范和构建入口，并确定后续包装与发布的范围 |

编码细节沿用 [C++ 编码规范](CODING_RULES.md)：类型使用大驼峰，函数与文件使用蛇形，形参加 `p_`，成员加 `m_`，显式使用 `this->`；接口注释说明 Tensor 形状、索引、所有权和计算图关系。

`FeaInp.from_inp` 解析文档。用 `to_part(name)` 可以单独取得一个零件定义并自行组装模型。用 `to_controller()` 导入整个模型时，内核创建 Part 和 Assembly 定义，恢复实例、参考点、集合、曲面、边界、约束和载荷定义；Controller 自带的 Solver 由调用方配置，工况目标通过原生接口提供。导出读取模型输入和已配置的静力工况。具体映射见 [INP 接口](INP.md)。
