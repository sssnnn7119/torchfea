# TorchFEA 新内核架构

组件直接持有定义、工作参数和计算所需的张量。每个计算中的组件只面向一个设备。多线程求解通过显式的 `shallow_copy(device)` 共享只读数据，隔离各线程的工况和工作区。

## 重构范围

**本次重构仅调整架构本身，算法沿用重构前的旧实现。** 调整范围包括职责划分、接口、数据组织、对象所有权和生命周期。

计算公式、单元离散与积分规则、本构关系、力与切线推导、约束处理、迭代与收敛策略、加载增量与回退规则，以及灵敏度计算方法均沿用旧实现，保持原有数值语义。接口和存储布局的调整以相同输入下的数值等价为验收依据，通过旧实现算例与数值对照验证。算法优化或替换作为独立任务讨论和实施。

## 本体与 Runtime 合并

### 组件与数据

以 `Couple` 为例，保留 `CoupleDefinition`、`CoupleParameters` 和 `Couple` 三种类型。定义记录参考点、实例和节点集的名称。刚性耦合使用空参数，`get_parameters()` 按需返回 `CoupleParameters{}`。组件保存解析后的引用、自由度编号、设备索引和初始相对位置，直接执行耦合运动学计算。

`Assembly` 用一组子组件表连接 Part、实例、参考点、约束、边界和载荷。调用方从当前装配取组件，直接调用 `assembly.gc_to_rgc(gc)`、`couple.modify_RGC(rgc)` 等方法。设备由当前装配确定，组件无需维护各自的设备表。自由度分配、GC 映射和约束顺序在初始化时确定，求解前后都可查询。

### 浅拷贝语义

`Assembly::shallow_copy(torch::Device p_device, bool p_share_components = true) const` 返回独立的 `std::shared_ptr<Assembly>`。调用点显式选择目标设备。默认共享同设备已准备好的只读子组件。数值求解从常驻装配创建独立组件。灵敏度分析每次从定义构建一份 CPU 装配，通过 `apply()` 依次切换工况。

| 数据                                                      | 同设备           | 跨设备                             |
| --------------------------------------------------------- | ---------------- | ---------------------------------- |
| 只读定义、拓扑、集合和大块 STL 编号表                     | 共享只读指针     | 共享同一指针                       |
| 名称、偏移、自由度区间等小字段                            | 按值复制         | 按值复制                           |
| 只读计算 Tensor，例如索引、形函数梯度、积分权重和材料系数 | 共享 Tensor 存储 | 每个目标设备执行一次 `.to(device)` |
| 当前工况、载荷绑定、GC、RGC 和迭代缓冲区                  | 各线程独立       | 各线程在目标设备独立分配           |

每个 Part 按注册名处理一次，引用同一 Part 的实例指向目标装配中的同一个 Part。具有父级引用的组件在目标树中重新绑定。只读且无需重绑的对象可以直接共享。载荷从本线程的 `WorkCondition` 弱引用对应的 `LoadParameters`，几何索引可以共享。切换工况时只更新本线程的绑定。

同设备的 `.to(device)` 可能返回原 Tensor。凡是要原地写入的数据，按用途新建缓冲区或用 `clone()` 复制初值。用户侧 Parameters 的构造、设置和查询仍逐字段复制到 CPU，保留计算图。浅拷贝只用于内核的计算对象。

### 从初始化到求解

1. `FEAController::initialize()` 从定义构建 CPU 模型，解析组件关系并完成编号。用户修改参数后，下一次计算从当前参数出发。
2. `solve()` 在关闭梯度记录的情况下，基于当前模型准备一份临时 CPU 装配，计算参考几何、积分数据和装配索引。常驻模型只保留输入、拓扑和编号。
3. Controller 规范化线程设备名。每个不同的目标设备从准备好的 CPU 装配浅拷贝一次。Solver 按线程配置分配本地装配，同设备的后续线程从该设备已有的装配浅拷贝。所有副本准备完成后开始调度。
4. 工作线程从任务树领取工况，绑定本地载荷并求解。根步骤使用传入的初值或零初值，子步骤延续父步骤的接受状态。Solver 按步骤保存独立的 CPU 结果。
5. 线程退出后，临时装配随局部所有权释放。异常路径同样先等待线程退出，再释放数据。常驻模型可继续查询或发起下一次求解。

例如线程配置为 `[cpu, cuda:0, cuda:0]` 时，三条线程各有一套工况和工作区。两条 GPU 线程共用同一份显存中的只读数据，CPU 到 GPU 的参考几何传输只发生一次。

### 灵敏度与验证

灵敏度分析在 CPU 上将带计算图的参数代入相同的组件计算流程，重新计算依赖参数的几何和材料量。同一设计下的多个工况共享这部分计算图，依次施加载荷。普通求解中关闭梯度得到的派生 Tensor 仅用于数值计算。

迁移时用同一模型核对三组结果。首先比较初始化后、求解中和求解后的 GC 到 RGC 映射，包括链式耦合。然后让同设备两条线程分别施加不同压力，验证共享的几何存储、独立的工作区和串并行结果。最后比较 CPU 与可用加速设备的解，并用有限差分核对 CPU 设计梯度。自定义材料和附加能量组件遵循同一套浅拷贝规则。

## 1. 整体关系

```mermaid
flowchart LR
    C[FEAController] --> A[Assembly]
    C --> S[StaticImplicitSolver]
    A --> P[Part]
    A --> I[Instance]
    I -. 引用 .-> P
    P --> E[Element]
    E --> M[Material]
    P --> F[Surface]
    A --> L[Load]
    A --> B[参考点、约束和边界]
    A -. shallow_copy .-> W[线程本地 Assembly]
    S --> W
    S --> R[StaticResult]
    R --> G[StaticSensitivityAnalyzer]
    D[AssemblyDefinition] --> G
    C --> D
```

## 2. 模型如何表达

### 2.1 组件的共同协议

| 类型       | 职责                                                   | 以 C3D4 为例                                         |
| ---------- | ------------------------------------------------------ | ---------------------------------------------------- |
| Definition | 持久化拓扑、离散配置和初始参数，创建组件               | 连接表和材料分区                                     |
| Parameters | 用 CPU Tensor 传递连续输入，复制时保留计算图并隔离存储 | 单元自身使用空参数，节点和材料各有参数记录           |
| 组件       | 解析引用、记录编号、准备数值数据并执行计算             | 根据参考坐标计算雅可比矩阵、梯度、积分权重和单元响应 |

父定义持有只读子定义。父组件按名称持有子组件，反向引用使用弱指针。组件通过 `get_definition()` 读取定义，通过 `get_parameters()` 和 `set_parameters()` 读写工作输入。载荷的数值按工况管理。

### 2.2 Part、单元与材料

[`Part`](../../src/include/part/part.h) 的拓扑与几何分别保存在：

| 数据                                            | 内容                                                                          |
| ----------------------------------------------- | ----------------------------------------------------------------------------- |
| `PartDefinition::m_order`                       | `uint8_t`，默认 1。大于 1 时将支持的一次实体单元升为二次单元                  |
| `PartDefinition::m_elements_def`                | 按块名保存 `std::shared_ptr<const ElementDefinition>`，连接表使用局部节点编号 |
| `ElementDefinition::m_elems`                    | 零起始连接表，行号就是块内局部单元编号                                        |
| `ElementDefinition::m_materials_def`            | 按名称保存的只读材料定义                                                      |
| `ElementDefinition::m_material_element_indices` | 按材料名保存作用行号，省略时覆盖整个块                                        |
| `PartDefinition::m_node_sets`                   | 节点集名称及零起始的局部节点行号                                              |
| `PartDefinition::m_surfaces_def`                | 按名称保存的 `SurfaceDefinition`，每组包含单元块名、局部行号列表和面号        |
| `PartParameters::m_nodes`                       | 用户提供的原始参考坐标 Tensor，形状 `[node, 3]`，保留几何设计变量的计算图     |
| `Part::m_nodes`                                 | 求解使用的参考坐标，包含升阶生成的边中点                                      |

构造 Part 前设置 `part_def->m_order = 2`，或直接使用 `PartDefinition(PartParameters(nodes), 2)`。大于 1 的值都只升阶一次，支持 C3D4 → C3D10、C3D6 → C3D15、C3D8 → C3D20。已有二次单元和自定义单元保持原样。

Part 在解析曲面前对所有待升阶单元的无向边去重，按较小端点编号、较大端点编号的顺序为新中点编号。相邻单元共用中点，遇到已有二次单元的同一条边时沿用其中点。两个端点都属于同一个节点集时，Part 本体将中点加入相应节点集。块名、块内行号、材料分区和局部面号保持不变。

`Part::get_nodes()` 和 `get_parameters().m_nodes` 返回原始节点。`Part::get_reference_nodes()` 按当前端点坐标生成中点，返回与位移编号对应的完整参考坐标。梯度通过均值运算回传到原始节点。

只检查网格或材料时，可以在 AssemblyDefinition 中注册一个未放置的 Part，沿用相同的构建流程。`AssemblyDefinition::create_component()` 在装配取得共享所有权后调用 `_bind_children()`，为直属组件绑定父节点。控制器随后调用 `assembly.initialize()` 完成编号。共享定义沿用原节点，栈上的定义由本体保存一份副本。Part 在构造时解析命名曲面并创建面单元，非法面号或无匹配单元的选择在此时报告。本体保活自己的定义，根节点的父指针为空。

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

auto &assembly = controller.initialize();
auto &solid = dynamic_cast<C3D4 &>(assembly.get_part("mesh").get_element("solid"));
solid.get_material().set_parameters(LinearElasticParameters(E, nu));
assembly.prepare();
```

对定义树使用 `add_*(definition, name)`。父定义接收具体类型的值并在内部保存共享指针。省略名称时，`_add` 在编译期从具体定义类名去除命名空间和 `Definition` 后缀，保留原有大小写。运行时从零开始选择可用编号，例如 `ReferencePointDefinition` 生成 `ReferencePoint_0`。自定义类沿用相同规则。显式名称重复会报错。只读查询使用 `get_elements()`、`get_materials()` 等接口。

实体单元允许先定义网格，再添加材料。调用 `block.add_material(material, "coating", std::vector<int64_t>{0, 3})` 可限制材料作用范围。每种材料按去重、升序排列的局部行号计算，重叠部分的能量、应力和切线相加。构建本体时检查所有单元行都有材料。多个材料须通过 `get_material(name)` 指定目标。

命名曲面沿用 Abaqus 的单元面选择。每组指定块名、块内零起始单元行号和零起始局部面号。升阶后，`Surface` 按各单元原有的面节点顺序提取连接表，并按 T3、T6、Q4、Q8 分组。

Part 本体在升阶完成后跨块统计所有面的完整节点集合，忽略绕序。只出现一次的面按原有绕序生成 `part_extern`。该曲面与用户定义曲面共享相同的本体和计算数据协议，每次构建重新提取，持久化定义中只保留引用它的名称。`get_triangle_mesh()` 以零件节点为索引，按面型分组返回三角形。

同一个 Part 的实例共享参考单元和面几何。实例分别保存放置变换和装配偏移。压力和接触通过弱引用访问选定的面组。

`Instance::get_nodes(indices)` 按 Part 局部节点编号返回装配坐标，省略编号时返回整份网格。压力和体力在准备阶段只查询去重后的受载节点，并由 `get_node_rgc_indices(indices)` 取得对应的位移索引。压力计算按同一份映射将当前节点坐标还原到各面组，供势能、力和切线积分共用。刚性耦合按节点集查询坐标，再减去参考点位置得到初始力臂。

`BaseElement` 提供与维度无关的接口。三维实体在 `Element3D` 中计算等参映射、积分、本构响应及切线。新增单元通过 `prepare()` 准备几何，在 `shallow_copy(device)` 中保留自身的具体类型和编号，并迁移已准备的张量。

单元类型固定的节点数、面数、面节点顺序、形函数系数和积分表使用 `constexpr` 常量及 STL 数组，C3D20 的三维积分表生成循环在编译期完成。实体单元在积分点处的自然坐标导数，以及 T3 / T6 / Q4 / Q8 的形函数值与自然坐标导数，也由原有多项式在编译期求值并保存为固定表。面节点查询通过只读 `std::span` 借用静态数组；运行期将预计算表复制为共享的 Tensor 规则。

材料直接接收积分点变形梯度，计算应变能密度、第一类 Piola 应力和一致切线。每个单元块有独立的材料工作参数。

### 2.3 Assembly 与实例

`AssemblyDefinition` 按名称保存子定义。每个实例通过 Part 名找到同一装配中的参考网格。初始化后实例直接引用该 Part。

装配成员按以下方式保存输入：

| 成员     | Definition                  | Parameters                                                                                                  |
| -------- | --------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 实例     | `InstanceDefinition`        | `InstanceParameters`                                                                                        |
| 参考点   | `ReferencePointDefinition`  | `ReferencePointParameters`                                                                                  |
| 约束     | 具体 `ConstraintDefinition` | 对应的具体参数结构体，当前使用 `CoupleParameters`                                                           |
| 边界条件 | 具体 `BoundaryDefinition`   | 对应的具体参数结构体，节点集和参考点分别使用 `BoundaryConditionParameters`、`BoundaryConditionRpParameters` |
| 载荷     | 具体 `LoadDefinition`       | 由 `WorkCondition` 按载荷名称提供                                                                           |

每个 Part 的本体以 `get_element(name)` 提供单元。实体单元以 `get_material()` 提供本块材料，两者都返回借用引用。设置材料参数时沿这条本体路径找到目标块。

`FEAController(std::move(assembly_def))` 接收完整的装配定义。未放置的 Part 也登记在 `m_parts_def` 中。独立使用时，调用 `assembly_def.create_component()` 直接取得 `std::shared_ptr<Assembly>`。

Assembly 按名称提供 `get_part`、`get_instance`、`get_reference_point`、`get_load`、`get_constraint` 和 `get_boundary`，返回对应组件的借用引用。

手动装配或后处理时，调用 `assembly.prepare()` 准备 CPU 数据。参数更新后重新准备，以刷新依赖这些输入的几何和材料量。

### 载荷与相互作用

通过 `AssemblyDefinition::add_load` 注册作用对象。每个 `WorkCondition::m_load_parameters` 按同名键提供参数。下表按构造函数顺序列出字段，参数张量依次展平后就是载荷 Jacobian 的列顺序。完整用例见 [test_loads.cpp](../../tests/cpp/test_loads.cpp)。

| 本体               | Definition 输入                                                          | Parameters 输入                                                    |
| ------------------ | ------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `Pressure`         | 实例名、曲面名                                                           | 压力                                                               |
| `ConcentrateForce` | 参考点名                                                                 | 全局力向量，3 分量                                                 |
| `Moment`           | 参考点名                                                                 | 与旋转向量共轭的力矩，3 分量                                       |
| `BodyForce`        | 实例名、单元块名                                                         | 单位参考体积上的全局力，3 分量                                     |
| `PenaltyDof`       | 对象名、零起始的局部 RGC 索引、可选对象类别 `auto` / `instance` / `rp`   | 刚度、目标位移                                                     |
| `SpringRpRp`       | 两个参考点名                                                             | 刚度、可选原长                                                     |
| `SpringRpPoint`    | 参考点名                                                                 | 刚度、固定端全局坐标、可选原长                                     |
| `SphericalJoint`   | 两个参考点名                                                             | 刚度、连接点全局坐标                                               |
| `SingleDoFJoint`   | 两个参考点名                                                             | 刚度、连接点全局坐标、局部自由方向，平移和旋转共 6 分量            |
| `Contact`          | 两个实例名、对应的两个曲面名、搜索余量、分批大小                         | 指数幅值、指数系数、法向点积过渡起点和终点、距离阈值、距离过渡比例 |
| `ContactSelf`      | 实例名、曲面名、初始法向筛选下限与上限、初始搜索倍率、搜索余量、分批大小 | 同 `Contact`，默认法向点积过渡起点为 −0.8                          |

```cpp
definition.add_load(torchfea::ConcentrateForceDefinition("tip"), "pull");
torchfea::WorkCondition step{"pull_step", {}};
auto pull = std::make_shared<torchfea::ConcentrateForceParameters>();
pull->set_force(torch::tensor({1., 0., 0.}, torch::kDouble));
step.m_load_parameters["pull"] = pull;
```

压力、集中力、力矩和体力从父工况的绝对值线性插值，根工况从零开始。单自由度罚载荷在根工况保持目标值并按进度缩放刚度，后续步骤从父工况分别插值刚度和目标值。弹簧、关节和接触沿用 Python 的被动相互作用规则，在整个加载步骤使用本步的完整参数。固定边界在工况之间保持一致，`BoundaryCondition` 默认固定节点的三个平移分量，`BoundaryConditionRp` 默认固定参考点的全部六个分量。

-   体力在准备几何时积分各节点的形函数，合并共享节点。每次更新仅需将全局体力密度乘以这些权重。
-   两种弹簧省略原长时由参考几何推算，双参考点弹簧也接受旧版的负数标记。推算值存入工作线程的当前工况，载荷 Jacobian 的末列对应运行时原长。
-   关节在第一个参考点的局部坐标系计算相对运动。球关节限制三个平移分量，单自由度关节保留指定的非零六维方向。两者都通过罚能贡献力和切线，`Couple` 继续通过坐标消元施加刚性耦合。
-   接触使用仓库内的 `thirdparty/ckdtree` 在 CPU 搜索面中点，随后在计算设备上按面组分批积分。自接触利用参考位置和法向排除初始邻接面，每个无序面组合只计一次。搜索与筛选不进入计算图，当前活动面上的力和切线支持自动微分。反向传播重算当前批次的中间量。

## 3. 初始化与自由度

### 3.1 构建和更新

`create_component()` 建立组件树，确定网格拓扑和节点数。`Part` 绑定单元和曲面，`Assembly` 绑定直属组件并解析实例与载荷的引用。`Assembly::initialize()` 计算自由度、约束执行顺序及固定掩码。变更拓扑时重新构造装配。

`prepare()` 先准备 Part、实例和参考点，再准备载荷、约束和边界。求解器使用的每份装配都有独立 RGC 缓冲区。求解结束时释放局部装配，保留模型输入和编号。

### 3.2 GC 与 RGC

`Assembly::initialize()` 在 CPU 本体上完成编号。初始化结束后，`assembly.get_num_rgc_dofs()` 返回完整自由度总数，`assembly.get_num_gc_dofs()` 返回消元后的独立自由度总数。

1. Assembly 按实例、参考点、载荷、约束、边界的顺序分配完整坐标，同组按 `std::map` 键顺序遍历。实例按升阶后的节点数分配三个平移分量，参考点具有三个平移和三个转动分量。其他组件可通过重写 `_get_required_rgc_dofs()` 声明附加坐标。
2. 实例、参考点、载荷、约束和边界继承 [AssemblyMember](../../src/include/component.h)，通过 `m_rgc_slice` 保存半开区间 `[start, end)`。用 `get_rgc_slice()` 和 `get_num_rgc_dofs()` 查询分配区间和长度。一个组件可以使用其他组件的自由度，例如边界自身占用零个坐标，`get_output_dofs()` 返回它固定的坐标。
3. Assembly 依次调用实例和载荷的 `set_required_DoFs(mask)`。约束按依赖逆序关闭从属坐标并激活驱动坐标，边界最后关闭固定坐标。按 RGC 顺序提取保留索引作为 GC 编号，并建立反向映射。

实体单元本体通过 `get_local_rgc_indices()` 返回 `ElementDofs` 的只读引用。`m_indices` 按单元连接顺序展平保存 Part 局部编号，`m_shape` 记录 `[单元, 节点, 分量]`。相邻单元共享节点的编号。同一 Part 的每个实例用自身的起始位置将局部编号映射到装配 RGC。实例的 `get_element_rgc_indices(name)` 和 `get_element_gc_indices(name)` 分别返回完整编号和独立编号的副本。固定、从属和未激活分量的直接 GC 编号为 `-1`。C API 和 Python 通过 `BaseElement::index_tensor()` 将单元编号转换为原形状的 CPU int64 Tensor。

`CoordinateLayout` 通过 STL 容器保存固定掩码、保留索引、反向映射和约束名称顺序。装配和实例共享同一份编号。装配的完整自由度数等于固定掩码的长度，`get_rgc_slice()` 返回从零开始的完整区间。`gc_to_rgc(gc)` 将独立位移写入完整坐标，按依赖顺序恢复耦合位移，最后将固定分量置零。直接查询使用初始化时的编号，求解时复用已准备的设备索引。

`ContactSelf`、`Contact` 和 `Pressure` 通过实例与 Part 本体的曲面连接表激活节点平移分量。面几何、压力积分和接触搜索由各本体使用相应的设备缓存计算。

每个 `LoadParameters` 只存一份一维张量 `m_values`，字段按载荷 Jacobian 的列顺序排列。以压力为例，`get_pressure()` 返回标量副本，`set_pressure(value)` 更新展平向量中的唯一分量。弹簧省略原长时，施加工况会根据参考几何补齐原长。查询当前计算值用 `assembly.get_load(name).get_parameter_values()`，返回设备上的一维副本并保留计算图。

`Couple` 在 `build_dofs()` 中解析驱动和从属坐标，准备时保存节点相对参考点的初始位置。`modify_RGC(rgc)` 使用这些相对位置和参考点的平移、转动重建节点位移。直接查询时可以从当前放置和参考点计算相对位置。

约束和边界通过 `get_output_dofs()` 提供完整坐标索引。CPU 编号完成后，Controller 通过 Assembly 将索引、固定掩码与坐标映射一同复制到工作设备。当前边界条件表示指定分量固定为零。`Couple` 以参考点驱动节点的有限转动刚性运动，并在残差和切线中计入运动学映射的影响。

### 3.3 Tensor 约定

| 数据               | 形状与语义                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------------- |
| 参考节点           | `[node, 3]`                                                                                          |
| 运行时单元连接矩阵 | 由 STL 拓扑生成，`[element, node]`，`int64`，零起始局部节点索引                                      |
| 运行时曲面连接矩阵 | 按块名、局部行号与面号提取，`[face, node]`，`int64`，面类型为 T3、Q4、T6 或 Q8，原有节点顺序决定方向 |
| GC / RGC           | 一维 `float64` 向量，位于当前装配的设备                                                              |
| 等参映射雅可比     | `[element, quadrature, 3, 3]`                                                                        |
| 参考形函数梯度     | `[element, quadrature, node, 3]`                                                                     |
| 参考体积积分权重   | `[element, quadrature]`                                                                              |
| 变形梯度           | `[element, quadrature, 3, 3]`                                                                        |
| COO 切线           | 索引 `[2, nnz]`，数值 `[nnz]`                                                                        |

查询接口按各自契约交付引用或结果 Tensor。`const` 引用表达只读借用，副本隔离由显式的数据复制保证。参数查询统一通过结构体的按字段 `clone()` 交付独立副本，保留计算图；其他查询接口在声明中明确存储和有效期约定。

## 4. 从组件计算到全局组装

[`EnergyProvider`](../../src/include/energy_provider.h) 独立定义实例、单元和载荷的计算接口。单元继承 `Component` 和 `EnergyProvider`，实例和载荷继承 `AssemblyMember` 和 `EnergyProvider`。给定完整位移，返回势能、局部力贡献，或同一状态下的力与一致切线。

实例在各积分点计算变形梯度，调用材料本构，再积分得到内力和切线。载荷计算外力及其随位移变化的切线。Assembly 汇总各组件贡献，采用以下符号约定。

```text
总势能 Π = 应变能 − 外载势
平衡残差 R = 内力 − 外力
切线 K = ∂R / ∂GC
```

完整坐标接口 `assemble_rgc_force()` 和 `assemble_rgc_system()` 提供完整残差及切线，支持反力等后处理。独立坐标接口 `assemble_gc_force()` 和 `assemble_gc_system()` 将约束贡献逆序映射至独立分量，形成求解系统。

`ForceContribution` 保存带索引的力项，`ForceAndTangent` 还保存 COO 切线项，`System` 表示全局组装结果。

准备几何时，`Element3D` 在每个实体单元块内按有序节点对去重，`Pressure` 在同一载荷选中的全部曲面内去重。每个节点对对应一个按行展开的 `3×3` 切线块，`m_index_matrix_coalesce` 记录局部节点对到该块的映射。气压还按节点合并力项，`m_index_force_coalesce` 覆盖同一载荷的所有面型。不同载荷保持独立。

Newton 迭代只复用索引和映射。每次求值重新计算各项贡献，用 `index_add_` 累加到新建张量中，保留自动微分关系。实例对合并后的实体切线块执行 `R K Rᵀ` 并添加实例偏移。自定义实体单元向实例返回切线时也应将每个节点对的九个分量连续排列。跨单元块、载荷和约束的剩余重复项在构造求解器 CSR 时合并。

## 5. 工况与静力求解

`FEAController` 通过 `unique_ptr<StaticImplicitSolver>` 持有当前求解器。构造 Controller 时可以传入 `StaticOptions`，后续通过 `get_solver()` 配置工况，或通过 `set_solver()` 转交新的求解器。求解器借用引用在替换或 Controller 销毁前有效。

`controller.initialize()` 从当前 AssemblyDefinition 重建本体并分配自由度，返回 CPU 上的 `Assembly &`。独立使用装配时，先调用 `assembly_def.create_component()`，再调用 `assembly->initialize()`。

内核由 `FEAController::solve()` 单向调用 `StaticImplicitSolver::solve()`。

1. `controller.solve()` 使用控制器持有的 Assembly，首次求解时自动初始化，后续求解复用本体及其工作参数。每次省略初值时，所有根工况都从零位移开始。`controller.solve(gc0)` 接受按根工况名索引的初值映射。
2. Controller 校验已提供的初值，创建 CPU 装配，按设备去重并复制到各工作设备。设备表和初值映射通过常量引用传给 Solver。
3. Solver 按 `m_worker_devices` 的顺序逐个分配线程，从设备表中查找对应的计算数据。同设备的线程共享全部非载荷组件和装配编号，各自持有当前工况、载荷和 RGC 缓冲区。Solver 调度工况树，执行数值求解并保存结果。
4. 工作线程结束后，Solver 按注册顺序保存结果，Controller 释放各设备的计算数据。重新初始化模型、替换求解器或开始下一次求解时清空旧结果。

常驻装配上的 `set_parameters()` 立即更新工作输入，下一次求解使用这些值。修改 Definition 后显式调用 `initialize()`，重新取得 Assembly 和 Part 的引用。保存模型时仍写入 Definition。

[`StaticImplicitSolver`](../../src/include/solver/static/solver.h) 通过 `add_step()` 注册步骤。不传父工况时，每个步骤都是独立的根，从零载荷和本次求解的初始 GC 出发。显式指定已注册的父工况后，该步骤使用父工况的载荷和收敛位移作为起点。

求解器按注册顺序保存 `Step`。每个 `Step` 包含一个 `WorkCondition` 和可选的父工况索引。`WorkCondition` 持有全部载荷的绝对目标参数。`assembly.apply(parent, target, alpha)` 调用各载荷的插值算法，`alpha` 表示从父工况到目标工况的进度。全部载荷就绪后，`Assembly::m_work_condition` 接收当前设备的插值参数，各 `BaseLoad::m_parameters` 弱引用其中的同名记录。切换工况只替换当前线程的记录。灵敏度分析在独立 CPU 工况中为选定载荷建立可求导的参数副本。

一次求解包含：

1. 从父步骤的收敛 GC 或根初始猜测出发。
2. 尝试一个加载增量，执行 Newton 平衡迭代与势能回溯线搜索。
3. 接受成功增量并增长步长；失败时缩小增量重试。
4. 保存接受状态与加载进度，到达目标后标记收敛。

结果按步骤注册顺序返回。`solver.get_step(name)` 查询输入工况，`solver.get_result(name)` 查询最近一次求解的具名结果，`solver.get_results()` 查询整棵工况树的结果。求解前结果列表为空。

`StaticResult::m_work_condition` 保存目标工况。`get_accepted_condition()` 返回与 `m_gc` 对应的载荷，收敛时复用目标，提前停止时取 `m_accepted_condition` 中的实际载荷。`m_factor` 表示从父工况到目标工况的加载进度。跳过的后代保留目标，`m_gc.defined()` 为假。零自由度的已求解工况则有长度为零的 GC 张量。

### 模型和结果存档

```cpp
controller.save_model("model.tfea");
auto model = torchfea::FEAController::load_model("model.tfea", {torch::kCPU});
const auto results = model->solve();
results.front().save("root.tres");
const auto root = torchfea::StaticResult::load("root.tres");
```

-   `.tfea` 的 `definition` 成员保存 `AssemblyDefinition` 树和定义中的初始参数。`solver` 成员保存求解设置、工况顺序、父子关系和各工况的全部载荷参数。升阶 Part 保存原始节点、连接表和 `m_order`，中间节点按原始节点和边的端点索引重建。本体 `set_parameters()` 的修改作用于工作模型，持久化时将参数写回定义。
-   `load_model()` 恢复完整工况树，调用 `solve()` 即可求解。省略设备列表时沿用文件中的配置。示例中指定 CPU，可读取在 CUDA 上保存的模型。
-   每份结果保存一步的 `StaticResult`。对相同模型调用 `assembly.prepare()`，再执行 `assembly.apply(nullptr, result.get_accepted_condition(), 1.)`，可直接重放已接受的载荷。随后用 `result.m_gc` 组装力或重建完整位移。
-   两类文件均为带类型和版本标识的 ZIP。张量保留形状和数据类型，读回时使用独立的 CPU 存储。计算图、计算缓存和矩阵分解在分析时重建。
-   调用方可用 `model->solve({{root.m_work_condition.m_name, root.m_gc}})` 热启动根工况，也可将模型定义和存档的收敛结果直接交给分析器求导。

#### 定义树的读写

`.tfea` 使用 `TorchFEA.Model.7`，包含 `format`、`model_hash`、`definition` 和 `solver`。`.tres` 使用 `TorchFEA.StaticResult.3`，包含 `format`、`model_hash`、`work_condition`、`gc` 和 `status`。`model_hash` 是装配定义字节的 64 位 FNV-1a 哈希，编码为 16 位小写十六进制数。工况、求解设置和执行状态独立于模型身份。

-   [`FEAController`](../../src/kernel/controller.cpp) 调用 [`AssemblyDefinition::serialize()` 和 `deserialize()`](../../src/kernel/assembly/assembly.cpp) 读写定义树。父定义按名称组织子定义。[`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 调用 `StaticOptions` 读写求解配置，按注册顺序保存工况和父工况名。
-   模型存档按持久定义计算哈希。求解器通过 `Assembly::get_model_hash()` 按同一字段顺序记录实际工作参数。零件和单元的 `write_inputs()` 保留原始拓扑，材料与附加能量的 `get_input_definition()` 提供当前参数。
-   单元、面单元、材料、附加能量、载荷、约束和边界的定义基类各自维护[类型注册表](../guide/io.md#扩展类型注册)。`TaggedDefinition::serialize()` 写入 `get_type()` 提供的名称，再调用 `write_fields()`。各族 `deserialize()` 按名称选择已注册的字段读取函数。六种三维实体单元共用 [`Element3DDefinition`](../../src/kernel/part/elements/dimension3/element_3d.cpp) 的字段布局。
-   [`PressureDefinition`](../../src/include/assembly/loads/pressure.h) 保存实例和曲面名，与 `PressureParameters` 共用类型名 `Pressure`。求解器和单步结果共用 [`WorkCondition`](../../src/kernel/assembly/work_condition.cpp) 的读写方法。工况持有名称和载荷参数表。`LoadParameters` 读写类型名及一维 `m_values`，并调用 `check_values()` 校验。弹簧省略原长时，装配根据参考几何计算原长。
-   定义类型匹配失败时，子定义、装配定义和模型的读取函数逐级返回空指针。载荷参数类型匹配失败时，模型读取返回空指针，结果读取返回空的 `StaticResult`。命令行读取此类模型时返回 `2`，C 接口读取此类模型或结果时返回 `TORCHFEA_IO_ERROR`。

### 静力迭代与回退

[`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 的单工况流程以 Python 提交 `1bd4599` 中的 `solver/static/solver.py` 为基准。每次尝试载荷增量时，`_solve_iteration` 都从上一次接受的位移开始，清零 Newton 方向、线搜索步长和两个独立的计数器。

`_solve_linear_equation` 按刚度对角项的绝对值开方做对称缩放，零缩放系数替换为 1。前一次线搜索的 `alpha < 0.1` 时，连续小步计数加一，否则清零。按表中顺序选择第一条满足的规则。

| 条件                                                         | 线性求解方法                   | CG 容差 | CG 迭代上限 |
| ------------------------------------------------------------ | ------------------------------ | ------- | ----------- |
| CPU、缩放后残差的最大绝对值小于 `1e-2`，或连续小步计数大于 5 | 直接法，求解后清零连续小步计数 | —       | —           |
| 连续小步计数为 1 至 5                                        | CG                             | `1e-5`  | 3000        |
| 连续小步计数为 0                                             | CG                             | `1e-3`  | 1200        |

第一次求解的 `alpha` 初值为 0，因此首次使用 CG 时采用 3000 次上限。CG 将 CSR 矩阵保留在计算设备上，以缩放后的上一轮 Newton 方向为初值，按残差平方范数与右端项平方范数之比判断收敛。达到上限后返回当前近似解，交给线搜索。直接法在 CPU 上执行，x86 优先使用 PARDISO，不可用或失败时回退到 Eigen SparseLU，其他架构使用 Eigen SparseLU。

`_line_search` 从 `alpha = 1` 开始。势能非有限、未满足充分下降条件或位移增量超过 `m_maximum_step_length` 时，步长减半。步长低于 `1e-12` 时退回本轮初始位移，残差超过容差则本次增量失败。对非零步长，另一个计数器 `low_alpha` 在 `alpha < 0.1` 时加一，否则减五且下限为零。计数超过 10 时放弃本次增量。

线搜索接受非零步长后，本轮更新前的残差最大绝对值和未缩放的 Newton 位移修正量最大绝对值都小于 `StaticOptions.m_tolerance` 时，当前载荷增量收敛。Python 对应选项为 `StaticOptions(tolerance=...)`，默认值为 `1e-5`。该选项独立于上表中的 CG 容差。

`_solve_with_cutback` 在失败时恢复最后接受的载荷和位移。默认将失败增量减半，成功后将增量放大至 1.5 倍，并限制在剩余加载范围内。一个工况内失败次数累计达到 12 次或当前失败增量已达到最小值 `1e-4` 时停止重试。

### 工作线程与工况调度

`StaticOptions::m_worker_devices` 的每一项对应一个工作线程。例如 `{torch::Device("cpu"), torch::Device("cpu"), torch::Device("cuda:0")}` 分配两个 CPU 线程和一个 GPU 线程。空列表在 CPU 上由调用线程执行。

`InitialGC` 是 `std::map<std::string, torch::Tensor>`。键为已登记的根工况名，值为长度等于独立自由度数的一维有限 float64 张量。例如 `controller.solve({{"preload", gc0}})` 只为根工况 `preload` 指定初值。工作线程按名称查找初值，未指定时直接在当前设备创建零向量。C 和 Python 接口仍接受一个供所有根工况共用的张量，由 C 接口转为名称映射。初始位移只用于本次求解。

每次求解先按设备去重并准备装配。根工况立即就绪，同级任务按注册顺序领取。父工况的收敛位移作为子工况的初值，跨设备时将位移传到目标设备。线程各自绑定载荷并维护迭代工作区。

并行求解时，日志用 `[task=route_1_0.06kPa worker=3 device=cuda:0]` 标识工况。编号从 1 开始，对应设备列表中的位置。INFO 记录任务开始、父工况、结束和耗时，DEBUG 记录每次 Newton 迭代。求解结束时，`tasks` 是各线程实际尝试的任务数，`busy_s` 是计算任务及同步设备的累计墙钟秒数，`pool_s` 是线程池从启动到全部线程结束的墙钟秒数。`busy_s / pool_s` 反映线程有任务的时间比例，包含等待线性求解和设备同步的时间，不能直接当作硬件利用率。

结果按注册顺序返回，位移保存在 CPU 上。通过 `assembly.gc_to_rgc(result.m_gc)` 查询节点位移。计算应力或内力时，先调用 `assembly.prepare()`，再通过对应组件取值。

## 6. 设计变量与伴随灵敏度

[灵敏度模块](../../modules/sensitivity/CMakeLists.txt) 链接有限元内核。`StaticSensitivityAnalyzer` 独立持有 `AssemblyDefinition` 和按工况名索引的 `StaticResult`。这些数据可来自同一次求解，也可来自模型与结果文件。加入结果时核对模型哈希。

[分析器](../../modules/sensitivity/sensitivity_analyzer.h) 每次调用选取一个或多个收敛工况，构建并准备一份 CPU 装配。各工况复用同一组组件和 RGC 工作区。载荷 Jacobian、刚度分解和伴随方程均在 CPU 上计算。

| 方法                                                                      | 返回值                                                                                            |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `get_jacobian(steps, loads)`                                              | 按工况名、载荷名索引的位移 Jacobian，形状为 `[n_gc, n_load_parameters]`。省略载荷名时计算全部载荷 |
| `get_sensitivity(steps, design, apply_design, objective)`                 | 联合标量目标对设计张量的总导数                                                                    |
| `get_jacobian_sensitivity(steps, loads, design, apply_design, objective)` | 联合目标允许依赖指定载荷的 Jacobian。载荷列表为空时仅计算普通灵敏度                               |

计算设计灵敏度时，分析器创建可求导的 CPU 叶张量，调用一次 `apply_design(definition, design)`。回调将带计算图的坐标、材料或姿态写入定义副本。

回调后的定义哈希须与平衡点相同。分析器依次调用 `create_component()`、`initialize()` 和 `prepare()`，再通过 `apply(nullptr, result.m_work_condition, 1.)` 恢复目标载荷。设计点改变时，先用新定义求解，再以新结果构造分析器。

目标回调执行一次。每个 `StaticSensitivityState` 独立保存 `m_gc` 和 `m_jacobian`，引用本次分析的装配和对应的 `WorkCondition`。`get_assembly()` 在共享装配上施加该工况并返回只读引用。先读取当前工况的载荷值，再访问下一个状态的装配。`enable_load_gradients(names)` 为指定载荷绑定独立的可微参数，保留原求解结果。分析结束后返回脱离计算图的 CPU 张量。

以下示例以原始节点坐标为设计变量，联合两个工况的位移和压力响应。工况名、Part 名和载荷名按实际模型填写。

```cpp
const StaticSensitivityAnalyzer analyzer(controller.get_definition(), results);
const auto nodes = controller.get_definition().get_parts().at("mesh")->m_parameters.m_nodes;
const auto apply_design = [](AssemblyDefinition &p_definition, const torch::Tensor &p_nodes)
{
    p_definition.set_part_parameters("mesh", PartParameters(p_nodes));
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

[静力灵敏度实现](../../modules/sensitivity/sensitivity_analyzer.cpp) 沿用旧版 Python 的伴随求解流程。以下记约化残差为 R，广义坐标为 GC，设计变量为 x，载荷参数为 p，切线为 K = ∂R/∂GC。内置静力单元与保守载荷沿用对称切线假设。

**载荷 Jacobian** 先施加目标工况并分解刚度 K。分析器为每个选中的载荷复制当前工况的参数，将副本的 `m_values` 设为可求导的叶子张量。对应的载荷通过弱引用读取这份副本。分析器按给定载荷顺序和各个载荷的参数顺序逐列计算残差的 Jacobian 向量积，得到 Rdp，复用刚度分解求解 `K * jacobian = -Rdp`，最后按载荷名切分各列。

**普通灵敏度** 先调用 `apply_design` 绑定设计变量并构建可微装配。分析器逐工况施加载荷，在 `NoGradGuard` 下分解平衡点刚度 K，为每个工况的 GC 开启梯度。目标函数的第一次反传得到直接设计梯度与位移偏导 LdU。普通目标应依赖至少一个所选工况的 GC。分析器逐工况求解 `K * W = -LdU`，调用 `apply()` 恢复对应载荷，组装残差 R，再对 `Wᵀ R` 反传，将隐式响应累加到设计梯度。

**Jacobian 灵敏度** 先施加设计变量并构建可微装配，再逐工况施加载荷、分解 K 并计算 Jacobian。将每一步的 GC 和 Jacobian 设置为独立叶子，联合目标只反传一次，得到 Ldx 和 Ldy。分析器逐工况恢复载荷，按请求中的载荷顺序遍历各自的 Jacobian 列。每列的残差和切线来自同一次装配。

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

| 路径                                                              | 内容                                                    |
| ----------------------------------------------------------------- | ------------------------------------------------------- |
| `src/include/controller.h`、`src/kernel/controller.cpp`           | 模型、线程装配和求解器的生命周期管理及求解入口          |
| `src/include/component.h`、`src/include/energy_provider.h`        | Part 与 Assembly 共用的组件协议、参数基类、能量贡献接口 |
| `src/include/part/`、`src/kernel/part/`                           | Part 定义、几何参数、共享参考单元与面数据               |
| `src/include/assembly/`、`src/kernel/assembly/`                   | Assembly、实例、参考点及装配条件                        |
| `part/elements/dimension3/`                                       | 三维实体单元及积分规则                                  |
| `part/elements/materials/`                                        | 本构接口与具体材料                                      |
| `assembly/loads/`、`assembly/constraints/`、`assembly/boundarys/` | 载荷、运动学约束与边界条件                              |
| `src/include/solver/`、`src/kernel/solver/`                       | 稀疏线性求解与静力求解                                  |
| [`modules/sensitivity/`](../../modules/sensitivity/)              | 独立的静力灵敏度分析                                    |
| `src/include/serialization/`、`src/kernel/serialization/`         | ZIP 存档、基本字段、具名集合和工况读写                  |
| `example/kernel/`                                                 | 直接调用内核的完整算例                                  |
| `tests/cpp/`                                                      | 单元积分、耦合、组装、工况分支与灵敏度验证              |

`part/`、`assembly/`、`solver/` 和 `serialization/` 分别位于头文件和实现目录下，具体类型采用配对的同名头文件与源文件。共用协议位于 `src/include/`，其中能量贡献的非内联实现位于 `src/kernel/energy_provider.cpp`。

当前 CMake 构建 C++20 静态库 `torchfea_kernel`，依赖外部 LibTorch。已接入 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，`LinearElastic` 和[七种超弹性材料](PYTHON.md#超弹性材料)、随动压力、参考点刚性耦合，以及节点和参考点的零位移边界。当前 `LinearElastic` 采用 Green–Lagrange 应变的 St. Venant–Kirchhoff 能量形式。

现有 CTest 包含 `solid_elements`、`surfaces`、`couple`、`static_kernel`、`component_parameters`、`neo_hookean`、`inp`、`archive` 和 `loads` 九组验证，覆盖积分体积、形函数梯度、有限转动耦合、能量与力的一致性、切线差分、分支步骤，以及材料和几何设计的伴随差分对照。曲面验证覆盖六种实体单元的原有面节点顺序、跨单元块的局部行选择、T3 / T6 / Q4 / Q8 压力积分及其几何和载荷参数梯度，并与重构前的行列式积分结果对照；进一步验证同一 Part 跨实例共享参考面、不同实例的放置和索引独立，以及几何与选择更新后的快照隔离。参数与计算数据验证覆盖输入和查询副本隔离、原始 Tensor 的梯度回传、单元块共享所有权、子本体的父指针及定义生命周期，以及同一 Part 的多实例共享计算快照。旋转实例的力和切线分别与能量自动微分和差分对照；不同 Controller 的运行代保留各自的快照，并验证每次求解前清理旧设备树并重新取得 Assembly，以及 Assembly 独立构造、更新、求解和销毁时的生命周期；独立单元 装配 在源单元与材料模型销毁后仍可计算能量、力、切线和参数梯度。

`C3D15` 第一面按角点 `0, 2, 1` 的绕序使用中点 `8, 7, 6`。标准楔体平移后的封闭面体积积分与三角网格有向体积均为 1。

扩展具体单元时提供自然坐标积分规则；扩展材料时提供能量、应力、切线和运行参数构建；扩展载荷时提供目标定义、参数插值与能量响应；扩展约束时提供自由度依赖、运动学重建及力与切线映射。
