# TorchFEA 新内核架构

控制器保存可编辑的模型定义。初始化时，组件从定义快照建立引用、拓扑和自由度编号。求解器处理各工况的平衡方程，调度器管理设备和线程。灵敏度模块从定义和收敛结果重建设计点的计算图。

## 重构范围

**本次重构仅调整架构本身，算法沿用重构前的旧实现。** 调整范围包括职责划分、接口、数据组织、对象所有权和生命周期。

计算公式、单元离散与积分规则、本构关系、力与切线推导、约束处理、迭代与收敛策略、加载增量与回退规则，以及灵敏度计算方法均沿用旧实现，保持原有数值语义。接口和存储布局的调整以相同输入下的数值等价为验收依据，通过旧实现算例与数值对照验证。算法优化或替换作为独立任务讨论和实施。

## 本体与 Runtime 合并

### 组件与数据

每个组件对应一个设备，持有只读定义、编号和本设备的计算张量。准备几何、组装力和切线都由组件完成。模型输入由定义和参数描述，当前载荷由工况提供。

以 `Couple` 为例，`CoupleDefinition` 记录参考点、实例和节点集的名称。`CoupleParameters` 是空参数记录。`Couple` 保存从属节点和驱动参考点的自由度，准备后还缓存设备索引与初始力臂。`Assembly::gc_to_rgc()` 依次调用约束的 `modify_RGC()`，在同一套组件上恢复完整位移。

### 浅拷贝语义

`Assembly::shallow_copy(torch::Device p_device, bool p_share_components = true) const` 返回独立的 `std::shared_ptr<Assembly>`。调用点显式选择目标设备。默认共享同设备已准备好的只读子组件。数值求解从常驻装配创建独立组件。灵敏度分析每次从定义构建一份 CPU 装配，通过 `apply()` 依次切换工况。

| 数据                                                      | 同设备           | 跨设备                             |
| --------------------------------------------------------- | ---------------- | ---------------------------------- |
| 只读定义、拓扑、集合和大块 STL 编号表                     | 共享只读指针     | 共享同一指针                       |
| 名称、偏移、自由度区间等小字段                            | 按值复制         | 按值复制                           |
| 只读计算 Tensor，例如索引、形函数梯度、积分权重和材料系数 | 共享 Tensor 存储 | 每个目标设备执行一次 `.to(device)` |
| 当前工况、载荷绑定、GC、RGC 和迭代缓冲区                  | 各线程独立       | 各线程在目标设备独立分配           |

每个 Part 按注册名处理一次，引用同一 Part 的实例指向目标装配中的同一个 Part。具有父级引用的组件在目标树中重新绑定。只读且无需重绑的对象可以直接共享。载荷从本线程的 `WorkCondition` 弱引用对应的 `LoadParameters`，几何索引可以共享。切换工况时只更新本线程的绑定。

同设备的 `.to(device)` 可复用原 Tensor。工作线程为原地写入的数据分配独立缓冲区。配置 `[cpu, cuda:0, cuda:0]` 对应三套工况和工作区，两条 GPU 线程共享一份只读的显存数据。

## 1. 整体关系

```mermaid
flowchart LR
    C[FEAController] --> D[可编辑的 AssemblyDefinition]
    D -->|create_component| F[独立的定义快照]
    C --> A[常驻 CPU Assembly]
    A -->|持有| F
    A --> P[Part]
    A --> I[Instance]
    I -. 引用 .-> P
    P --> E[BaseElement]
    E --> M[材料与附加能量]
    P --> S[Surface]
    A --> L[载荷、约束、边界和参考点]
    C --> B[StaticImplicitSolver]
    B --> T[TaskScheduler]
    A -->|shallow_copy 和 prepare| U[各设备的 Assembly]
    T -->|绑定| W[线程本地 Assembly]
    U -->|共享几何| W
    B --> R[StaticResult]
    R -->|收敛结果| G[StaticSensitivityAnalyzer]
    D --> G
    G -->|重建设计点| H[可微 CPU Assembly]
```

## 2. 模型定义与组件

### 2.1 组件的共同协议

| 类型       | 职责                                                   | 以 C3D4 为例                                         |
| ---------- | ------------------------------------------------------ | ---------------------------------------------------- |
| Definition | 持久化拓扑、离散配置和初始参数，创建组件               | 连接表和材料分区                                     |
| Parameters | 用 CPU Tensor 传递连续输入，复制时保留计算图并隔离存储 | 单元自身使用空参数，节点和材料各有参数记录           |
| 组件       | 解析引用、记录编号、准备数值数据并执行计算             | 根据参考坐标计算雅可比矩阵、梯度、积分权重和单元响应 |

定义按名称组织子定义，组件按名称持有子组件，子组件通过弱引用访问父组件。载荷的数值单独归入 `WorkCondition`。

-   **编辑定义**　在控制器的 `get_definition()` 上更新定义和参数。例如 `set_part_parameters(name, PartParameters(nodes))` 替换指定零件的原始坐标。Python 使用 `controller.definition.get_part(name).parameters = fe.PartParameters(nodes)`。
-   **创建组件**　[`AssemblyDefinition::create_component()`](../../src/kernel/assembly/assembly.cpp) 递归复制子定义。各具体类型通过 `clone()` 保留类型和字段，材料、附加能量及其嵌套定义一并复制。组件在这份快照内通过 `_create_component()` 逐层构建，各层使用属于同一快照的定义。
-   **读取快照**　组件的 `get_definition()` 借用只读定义，`get_parameters()` 返回独立的参数副本。编辑源定义后调用 `controller.initialize()`，重新取得装配及其子组件。再次初始化前，当前装配沿用原有快照。
-   **保留计算图**　参数记录以 CPU Tensor 表示连续输入。开启梯度记录时，定义快照按字段复制并保留计算图。关闭梯度时，快照通过 `detached()` 保存独立数值。显式初始化遵循调用方的梯度模式，数值求解在 `NoGradGuard` 下执行。

### 2.2 Part、单元与材料

[`Part`](../../src/include/part/part.h) 使用零件局部编号。定义保存原始网格，组件按指定插值阶次建立计算网格。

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

`PartDefinition(PartParameters(nodes), 2)` 请求二次插值。构造零件时，`m_order > 1` 触发一次升阶。[`ElementDefinition`](../../src/include/part/elements/base.h) 提供两个扩展点。

| 方法                  | 实现对象               | 作用                                                                 |
| --------------------- | ---------------------- | -------------------------------------------------------------------- |
| `create_quadratic()`  | 支持升阶的一次单元定义 | 创建目标单元定义，复制材料分区和附加能量。返回空指针的单元保持原类型 |
| `get_midside_nodes()` | 二次单元定义           | 按局部中点顺序给出角点数量和边的两个端点，供新建和已有二次单元共用   |

内置映射为 C3D4 → C3D10、C3D6 → C3D15、C3D8 → C3D20。自定义单元通过这两个方法声明升阶关系与边顺序。[零件实现](../../src/kernel/part/part.cpp) 统一负责跨块编号和节点集扩展。

Part 在解析曲面前对所有待升阶单元的无向边去重，按较小端点编号、较大端点编号的顺序为新中点编号。相邻单元共用中点，遇到已有二次单元的同一条边时沿用其中点。两个端点都属于同一个节点集时，Part 本体将中点加入相应节点集。块名、块内行号、材料分区和局部面号保持不变。

`Part::get_nodes()` 和 `get_parameters().m_nodes` 返回原始节点。新增中点的端点编号保存在 `Part::m_midpoint_edges`。`Part::get_reference_nodes()` 按当前端点坐标生成中点，返回与位移编号对应的完整参考坐标。梯度通过均值运算回传到原始节点。

只检查网格或材料时，可以在 AssemblyDefinition 中注册一个未放置的 Part，沿用相同的构建流程。`AssemblyDefinition::create_component()` 在装配取得共享所有权后调用 `_bind_children()`，为直属组件绑定父节点。控制器随后调用 `assembly.initialize()` 完成编号。组件持有独立的定义快照。Part 在构造时解析命名曲面并创建面单元，非法面号或无匹配单元的选择在此时报告。本体保活自己的定义，根节点的父指针为空。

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
assembly.prepare();
const auto &solid = dynamic_cast<const Element3D &>(assembly.get_part("mesh").get_element("solid"));
const auto &material = solid.get_material("matrix");
```

对定义树使用 `add_*(definition, name)`。父定义接收具体类型的值并在内部保存共享指针。省略名称时，`_add` 在编译期从具体定义类名去除命名空间和 `Definition` 后缀，保留原有大小写。运行时从零开始选择可用编号，例如 `ReferencePointDefinition` 生成 `ReferencePoint_0`。自定义类沿用相同规则。显式名称重复会报错。只读查询使用 `get_elements()`、`get_materials()` 等接口。

实体单元允许先定义网格，再添加材料。调用 `block.add_material(material, "coating", std::vector<int64_t>{0, 3})` 可限制材料作用范围。每种材料按去重、升序排列的局部行号计算，重叠部分的能量、应力和切线相加。仅使用材料分区时，各分区合起来覆盖整个单元块。实体单元也可单独使用附加能量项。多个材料通过 `get_material(name)` 指定目标。

命名曲面沿用 Abaqus 的单元面选择。每组指定块名、块内零起始单元行号和零起始局部面号。升阶后，`Surface` 按各单元原有的面节点顺序提取连接表，并按 T3、T6、Q4、Q8 分组。

Part 本体在升阶完成后跨块统计所有面的完整节点集合，忽略绕序。只出现一次的面按原有绕序生成 `part_extern`。该曲面与用户定义曲面共享相同的本体和计算数据协议，每次构建重新提取，持久化定义中只保留引用它的名称。`get_triangle_mesh()` 以零件节点为索引，按面型分组返回三角形。

同一个 Part 的实例共享参考单元和面几何。实例分别保存放置变换和装配偏移。压力和接触通过弱引用访问选定的面组。

`Instance::get_nodes(indices)` 按 Part 局部节点编号返回装配坐标，省略编号时返回整份网格。压力和体力在准备阶段只查询去重后的受载节点，并由 `get_node_rgc_indices(indices)` 取得对应的位移索引。压力计算按同一份映射将当前节点坐标还原到各面组，供势能、力和切线积分共用。刚性耦合按节点集查询坐标，再减去参考点位置得到初始力臂。

`BaseElement` 提供与维度无关的接口。三维实体在 `Element3D` 中计算等参映射、积分、本构响应及切线。新增单元通过 `prepare()` 准备几何，在 `shallow_copy(device)` 中保留自身的具体类型和编号，并迁移已准备的张量。

单元类型固定的节点数、面数、面节点顺序、形函数系数和积分表使用 `constexpr` 常量及 STL 数组，C3D20 的三维积分表生成循环在编译期完成。实体单元在积分点处的自然坐标导数，以及 T3 / T6 / Q4 / Q8 的形函数值与自然坐标导数，也由原有多项式在编译期求值并保存为固定表。面节点查询通过只读 `std::span` 借用静态数组。运行期将预计算表复制为共享的 Tensor 规则。

材料直接接收积分点变形梯度，计算应变能密度、第一类 Piola 应力和一致切线。每个单元块按自身的材料分区准备本构计算所需的张量。

### 2.3 Assembly 与实例

`AssemblyDefinition` 按名称保存子定义。每个实例通过 Part 名找到同一装配中的参考网格。初始化后实例直接引用该 Part。

装配定义按组件名称组织输入。

| 成员     | Definition                  | Parameters                                                                                                  |
| -------- | --------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 实例     | `InstanceDefinition`        | `InstanceParameters`                                                                                        |
| 参考点   | `ReferencePointDefinition`  | `ReferencePointParameters`                                                                                  |
| 约束     | 具体 `ConstraintDefinition` | 对应的具体参数结构体，当前使用 `CoupleParameters`                                                           |
| 边界条件 | 具体 `BoundaryDefinition`   | 对应的具体参数结构体，节点集和参考点分别使用 `BoundaryConditionParameters`、`BoundaryConditionRpParameters` |
| 载荷     | 具体 `LoadDefinition`       | 由 `WorkCondition` 按载荷名称提供                                                                           |

每个 Part 的本体以 `get_element(name)` 提供单元。实体单元以 `get_material()` 提供本块材料，两者都返回借用引用。修改材料时在源定义中替换对应的材料定义，再重新初始化。

`FEAController(std::move(assembly_def))` 接收完整的装配定义。未放置的 Part 也登记在 `m_parts_def` 中。独立使用时，调用 `assembly_def.create_component()` 直接取得 `std::shared_ptr<Assembly>`。

Assembly 按名称提供 `get_part`、`get_instance`、`get_reference_point`、`get_load`、`get_constraint` 和 `get_boundary`，返回对应组件的借用引用。

手动装配或后处理时，调用 `assembly.prepare()` 准备 CPU 数据。每个工况通过 `assembly.apply()` 绑定本步的载荷，几何和材料可跨工况复用。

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
-   弹簧的原长按本次输入处理。显式给出原长时，它占载荷 Jacobian 的最后一列。省略原长时，弹簧根据参考几何推算，导数沿几何和固定端坐标的计算图回传。[双参考点弹簧](../../src/kernel/assembly/loads/spring_rp_rp.cpp) 还支持负数标记，此时保留输入列，原长按参考距离求值，标记对应的导数为零。
-   关节在第一个参考点的局部坐标系计算相对运动。球关节限制三个平移分量，单自由度关节保留指定的非零六维方向。两者都通过罚能贡献力和切线，`Couple` 继续通过坐标消元施加刚性耦合。
-   接触使用仓库内的 `thirdparty/ckdtree` 在 CPU 搜索面中点，随后在计算设备上按面组分批积分。自接触利用参考位置和法向排除初始邻接面，每个无序面组合只计一次。自动微分在当前活动面上计算力和切线的导数。反向传播重算当前批次的中间量。

## 3. 初始化与自由度

### 3.1 构建与准备

`create_component()` 建立组件树，确定网格拓扑和节点数。`Part` 绑定单元和曲面，`Assembly` 绑定直属组件并解析实例与载荷的引用。`Assembly::initialize()` 计算自由度、约束执行顺序及固定掩码。编辑定义后重新初始化，拓扑与节点数在构建时确定。

`prepare()` 先准备 Part、实例和参考点，再准备载荷、约束和边界。求解器使用的每份装配都有独立 RGC 缓冲区。求解结束时释放局部装配，保留模型输入和编号。

### 3.2 GC 与 RGC

`Assembly::initialize()` 在 CPU 本体上完成编号。初始化结束后，`assembly.get_num_rgc_dofs()` 返回完整自由度总数，`assembly.get_num_gc_dofs()` 返回消元后的独立自由度总数。

1. Assembly 按实例、参考点、载荷、约束、边界的顺序分配完整坐标，同组按 `std::map` 键顺序遍历。实例按升阶后的节点数分配三个平移分量，参考点具有三个平移和三个转动分量。其他组件可通过重写 `_get_required_rgc_dofs()` 声明附加坐标。
2. 实例、参考点、载荷、约束和边界继承 [AssemblyMember](../../src/include/component.h)，通过 `m_rgc_slice` 保存半开区间 `[start, end)`。用 `get_rgc_slice()` 和 `get_num_rgc_dofs()` 查询分配区间和长度。一个组件可以使用其他组件的自由度，例如边界自身占用零个坐标，`get_output_dofs()` 返回它固定的坐标。
3. Assembly 依次调用实例和载荷的 `set_required_DoFs(mask)`。约束按依赖逆序关闭从属坐标并激活驱动坐标，边界最后关闭固定坐标。按 RGC 顺序提取保留索引作为 GC 编号，并建立反向映射。

实体单元本体通过 `get_local_rgc_indices()` 返回 `ElementDofs` 的只读引用。`m_indices` 按单元连接顺序展平保存 Part 局部编号，`m_shape` 记录 `[单元, 节点, 分量]`。相邻单元共享节点的编号。同一 Part 的每个实例用自身的起始位置将局部编号映射到装配 RGC。实例的 `get_element_rgc_indices(name)` 和 `get_element_gc_indices(name)` 分别返回完整编号和独立编号的副本。固定、从属和未激活分量的直接 GC 编号为 `-1`。C API 和 Python 通过 `BaseElement::index_tensor()` 将单元编号转换为原形状的 CPU int64 Tensor。

`CoordinateLayout` 通过 STL 容器保存固定掩码、保留索引、反向映射和约束名称顺序。装配和实例共享同一份编号。装配的完整自由度数等于固定掩码的长度，`get_rgc_slice()` 返回从零开始的完整区间。`gc_to_rgc(gc)` 将独立位移写入完整坐标，按依赖顺序恢复耦合位移，最后将固定分量置零。直接查询使用初始化时的编号，求解时复用已准备的设备索引。

`ContactSelf`、`Contact` 和 `Pressure` 通过实例与 Part 本体的曲面连接表激活节点平移分量。面几何、压力积分和接触搜索由各本体使用相应的设备缓存计算。

每个 `LoadParameters` 用一维张量 `m_values` 保存本步显式输入，也是载荷 Jacobian 唯一的列来源。压力的 `get_pressure()` 返回标量副本，`set_pressure(value)` 更新唯一分量。`assembly.get_load(name).get_parameter_values()` 返回当前设备上的一维副本并保留计算图。

| 弹簧            | 省略原长                         | 显式给出原长                           |
| --------------- | -------------------------------- | -------------------------------------- |
| `SpringRpRp`    | 刚度，共 1 列                    | 刚度、原长，共 2 列                    |
| `SpringRpPoint` | 刚度、固定端的 3 个坐标，共 4 列 | 刚度、固定端的 3 个坐标、原长，共 5 列 |

例如 [`SpringRpPoint`](../../src/kernel/assembly/loads/spring_rp_point.cpp) 省略原长时，固定端坐标同时决定当前长度和参考长度。求导时两条路径都贡献到对应的坐标列。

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

查询接口按各自契约交付引用或结果 Tensor。`const` 引用表达只读借用，副本隔离由显式的数据复制保证。参数查询统一通过结构体的按字段 `clone()` 交付独立副本，保留计算图。其他查询接口在声明中明确存储和有效期约定。

## 4. 组件力学响应与全局组装

[`EnergyProvider`](../../src/include/energy_provider.h) 独立定义实例、单元和载荷的计算接口。单元继承 `Component` 和 `EnergyProvider`，实例和载荷继承 `AssemblyMember` 和 `EnergyProvider`。给定完整位移，返回势能、局部力贡献，或同一状态下的力与一致切线。

实例将节点位移转换到零件坐标系。实体单元在各积分点计算变形梯度，调用材料本构，再积分得到内力和切线。载荷计算外力及其随位移变化的切线。Assembly 汇总各组件贡献，采用以下符号约定。

```text
总势能 Π = 应变能 − 外载势
平衡残差 R = 内力 − 外力
切线 K = ∂R / ∂GC
```

完整坐标接口 `assemble_rgc_force()` 和 `assemble_rgc_system()` 提供完整残差及切线，支持反力等后处理。独立坐标接口 `assemble_gc_force()` 和 `assemble_gc_system()` 将约束贡献逆序映射至独立分量，形成求解系统。

`ForceContribution` 保存带索引的力项，`ForceAndTangent` 还保存 COO 切线项，`System` 表示全局组装结果。

准备几何时，`Element3D` 在每个实体单元块内按有序节点对去重，`Pressure` 在同一载荷选中的全部曲面内去重。每个节点对对应一个按行展开的 `3×3` 切线块，`m_index_matrix_coalesce` 记录局部节点对到该块的映射。气压还按节点合并力项，`m_index_force_coalesce` 覆盖同一载荷的所有面型。不同载荷保持独立。

Newton 迭代只复用索引和映射。每次求值重新计算各项贡献，用 `index_add_` 累加到新建张量中，保留自动微分关系。实例对合并后的实体切线块执行 `R K Rᵀ` 并添加实例偏移。自定义实体单元向实例返回切线时也应将每个节点对的九个分量连续排列。跨单元块、载荷和约束的剩余重复项在构造求解器 CSR 时合并。

### 材料与附加能量扩展

内核通过 [`MaterialsBase`](../../src/include/part/elements/materials/base.h) 和 [`ElementEnergy`](../../src/include/part/elements/dimension3/element_energy.h) 接收两类贡献。材料输出积分点应变能密度、应力和本构切线。附加能量项直接接收单元节点位移，贡献总势能、局部力与切线。积分点的应力和应变能密度只统计材料响应。

[拓扑优化模块](../../modules/topology/) 实现两种扩展。

-   `WeightedMaterial` 持有一个基础材料，按积分点比例缩放材料响应，嵌套包装时各层比例相乘。材料分区使用块内行号筛选比例张量。
-   `FSkewPenalty` 继承 `ElementEnergy`，使用物理坐标下的形函数 Hessian 计算稳定化能量、残差和切线。它与材料分别注册、分别准备，在单元组装时相加。

[`torchfea_topology`](../../modules/topology/CMakeLists.txt) 作为独立目标链接 `torchfea_kernel`，在模块内注册材料与能量定义。启用 `TORCHFEA_ENABLE_TOPOLOGY` 时，命令行程序和 C 接口链接该目标。通用单元、序列化和灵敏度流程均通过基类访问扩展。具体绑定集中在 [`src/api/topology.cpp`](../../src/api/topology.cpp)。

## 5. 工况与静力求解

[`FEAController`](../../src/include/controller.h) 通过 `unique_ptr<StaticImplicitSolver>` 持有求解器。构造时可传入 `StaticOptions`，随后通过 `get_solver()` 配置工况。C++ 的 `set_solver()` 接收移动后的独占指针，Python 对应方法复制求解选项、工况树和根工况初值。替换求解器时清空结果。

[`StaticImplicitSolver::add_step()`](../../src/include/solver/static/solver.h) 按登记顺序保存 `TaskScheduler::Step`。每一步包含一个 `WorkCondition` 和可选的父工况索引。每个工况持有全部载荷的绝对目标参数。省略父工况时建立独立的根，指定父工况时沿用其目标载荷和平衡位移作为起点。

### 求解职责

C++ 和 Python 都通过 `controller.solve()` 发起求解。

1. **控制器**　首次求解自动初始化。后续求解复用常驻装配的定义快照和自由度编号。控制器调用 `shallow_copy(torch::kCPU, false)` 和 `prepare()` 准备临时 CPU 装配，再按设备去重并复制到各工作设备。
2. **调度器**　[`TaskScheduler`](../../src/include/solver/task_scheduler.h) 从设备表取得装配，按 `m_worker_devices` 的顺序绑定工作线程，维护父子依赖与就绪队列。每个线程独立持有载荷、当前工况和 RGC 缓冲区。
3. **求解器**　[`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 校验根工况名称和初值维度，为每个就绪工况选取初值，执行增量加载、Newton 迭代和线搜索。回调将收敛标志返回调度器，结果按工况注册顺序写入各自的位置。
4. **资源释放**　调度器等待所有线程退出，控制器释放本次求解的设备装配。求解器保留独立的 CPU 结果快照。重新初始化、替换求解器或开始下一次求解时清空旧结果。

### 工况施加与结果

[`Assembly::apply(parent, target, alpha)`](../../src/kernel/assembly/assembly.cpp) 调用各载荷的 `interpolate_parameters()`，`alpha` 表示从父工况到目标工况的累计进度。全部参数就绪后，`Assembly::m_work_condition` 接收当前设备的插值参数，各 `BaseLoad::m_parameters` 弱引用其中的同名记录。切换工况只替换当前线程的记录。

`solver.get_step(name)` 查询登记的目标。`solver.get_result(name)` 和 `solver.get_results()` 分别查询最近一次求解的具名结果或整棵工况树的状态。求解器在重试期间保留上一次成功增量的位移，达到目标后才发布平衡解。

| 工况状态                   | `m_converged` | `m_work_condition`   | `m_gc`                       |
| -------------------------- | ------------- | -------------------- | ---------------------------- |
| 收敛                       | 真            | 工况名和完整目标载荷 | 一维 CPU 双精度平衡位移      |
| 未收敛或因父工况失败而跳过 | 假            | 仅工况名             | 空张量句柄，Python 为 `None` |

零自由度的收敛工况具有长度为零的 GC 张量。后处理、灵敏度和结果存档均使用收敛工况。命令行在 `summary.json` 中为每一步记录 `converged`、`not_converged` 或 `skipped`，仅为收敛工况写入 `.tres` 和可选的 `.vtu`。

### 模型和结果存档

```cpp
controller.save_model("model.tfea");
auto model = torchfea::FEAController::load_model("model.tfea", {torch::kCPU});
const auto results = model->solve();
if (results.front().m_converged)
{
    results.front().save("root.tres");
    const auto root = torchfea::StaticResult::load("root.tres");
    auto &assembly = model->get_assembly();
    assembly.prepare();
    assembly.apply(nullptr, root.m_work_condition, 1.);
    const auto residual = assembly.assemble_gc_force(root.m_gc);
}
```

-   `.tfea` 的 `definition` 保存可编辑的装配定义。升阶零件保存原始节点、连接表和 `m_order`，构建时重新生成中点。`solver` 保存求解设置、工况顺序、父子关系和各工况的全部载荷参数。
-   `load_model()` 恢复完整工况树。省略设备列表时沿用文件中的配置。示例中指定 CPU，可读取在 CUDA 上保存的模型。
-   `.tres` 保存一个收敛工况。`work_condition` 与 `gc` 分别记录目标载荷和平衡位移，`status` 记录执行设备和线性求解后端。未收敛或跳过的工况调用 `save()` 时直接返回，目标路径保持原样。
-   两类文件均为带类型和版本标识的 ZIP。张量保留形状和数据类型，读回时使用独立的 CPU 存储。计算图、计算缓存和矩阵分解在分析时重建。
-   热启动时，调用 `model->get_solver().set_initial_guess({{root.m_work_condition.m_name, root.m_gc}})` 设置已登记根工况的初值，再调用 `model->solve()`。灵敏度分析可直接使用模型定义与存档的收敛结果。

#### 定义树的读写

`.tfea` 使用 `TorchFEA.Model.4`，包含 `format`、`model_hash`、`definition` 和 `solver`。`.tres` 使用 `TorchFEA.StaticResult.2`，包含 `format`、`model_hash`、`work_condition`、`gc` 和 `status`。`model_hash` 是装配定义字节的 64 位 FNV-1a 哈希，编码为 16 位小写十六进制数。工况、求解设置和执行状态独立于模型身份。

-   [`FEAController`](../../src/kernel/controller.cpp) 调用 [`AssemblyDefinition::serialize()` 和 `deserialize()`](../../src/kernel/assembly/assembly.cpp) 读写定义树。父定义按名称组织子定义。[`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 调用 `StaticOptions` 读写求解配置，按注册顺序保存工况和父工况名。
-   模型存档对当前可编辑定义计算哈希。求解器调用 `assembly.get_definition().get_model_hash()`，对本次实际使用的定义快照计算哈希。两者使用同一份定义序列化规则。设计更新后重新初始化并求解，再保存配对的模型和结果。
-   单元、面单元、材料、附加能量、载荷、约束和边界的定义基类各自维护[类型注册表](../guide/io.md#扩展类型注册)。`TaggedDefinition::serialize()` 写入 `get_type()` 提供的名称，再调用 `write_fields()`。各族 `deserialize()` 按名称选择已注册的字段读取函数。六种三维实体单元共用 [`Element3DDefinition`](../../src/kernel/part/elements/dimension3/element_3d.cpp) 的字段布局。
-   [`PressureDefinition`](../../src/include/assembly/loads/pressure.h) 保存实例和曲面名，与 `PressureParameters` 共用类型名 `Pressure`。求解器和单步结果共用 [`WorkCondition`](../../src/kernel/assembly/work_condition.cpp) 的读写方法。工况持有名称和载荷参数表。`LoadParameters` 读写类型名及一维 `m_values`，并调用 `check_values()` 校验。省略原长的弹簧根据参考几何计算原长，存档保留原有输入长度。
-   定义类型匹配失败时，子定义、装配定义和模型的读取函数逐级返回空指针。载荷参数类型匹配失败时，模型读取返回空指针，结果读取返回空的 `StaticResult`。命令行读取此类模型时返回 `2`，C 接口读取此类模型或结果时返回 `TORCHFEA_IO_ERROR`。

### 静力迭代与回退

[`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 的单工况流程以 Python 提交 `1bd4599` 中的 `solver/static/solver.py` 为基准。每次尝试载荷增量时，`_solve_iteration` 都从上一次接受的位移开始，清零 Newton 方向、线搜索步长和两个独立的计数器。

`_solve_linear_equation` 按刚度对角项的绝对值开方做对称缩放，零缩放系数替换为 1。前一次线搜索的 `alpha < 0.1` 时，连续小步计数加一，否则清零。按表中顺序选择第一条满足的规则。

| 条件                                                         | 线性求解方法                   | CG 容差 | CG 迭代上限 |
| ------------------------------------------------------------ | ------------------------------ | ------- | ----------- |
| CPU、缩放后残差的最大绝对值小于 `1e-2`，或连续小步计数大于 5 | 直接法，求解后清零连续小步计数 | —       | —           |
| 连续小步计数为 1 至 5                                        | CG                             | `1e-5`  | 3000        |
| 连续小步计数为 0                                             | CG                             | `1e-3`  | 1200        |

每个增量初次调用线性求解器时 `alpha` 为 0，若此轮使用 CG，迭代上限为 3000。CG 将 CSR 矩阵保留在计算设备上，以缩放后的上一轮 Newton 方向为初值，按残差平方范数与右端项平方范数之比判断收敛。达到上限后返回当前近似解，交给线搜索。直接法在 CPU 上执行。x86 优先使用 PARDISO，加载、分解或求解失败时回退到 Eigen SparseLU，其他架构使用 Eigen SparseLU。

`_line_search` 从 `alpha = 1` 开始。势能非有限、未满足充分下降条件或位移增量超过 `m_maximum_step_length` 时，步长减半。步长低于 `1e-12` 时退回本轮初始位移，残差超过容差则本次增量失败。对非零步长，另一个计数器 `low_alpha` 在 `alpha < 0.1` 时加一，否则减五且下限为零。计数超过 10 时放弃本次增量。

线搜索接受非零步长后，本轮更新前的残差最大绝对值和未缩放的 Newton 位移修正量最大绝对值都小于 `StaticOptions.m_tolerance` 时，当前载荷增量收敛。Python 对应选项为 `StaticOptions(tolerance=...)`，默认值为 `1e-5`。该选项独立于上表中的 CG 容差。

`_solve_with_cutback` 遇到迭代未收敛、`NumericalError` 或 `c10::LinAlgError` 时，从上一次成功增量的位移缩步重试。输入维度等配置错误直接传回调用方。默认将失败增量减半，成功后将增量放大至 1.5 倍，并限制在剩余加载范围内。一个工况内失败次数累计达到 12 次或当前失败增量已达到最小值 `1e-4` 时停止重试。

### 工作线程与工况调度

`StaticOptions::m_worker_devices` 的每一项对应一个工作线程。例如 `{torch::Device("cpu"), torch::Device("cpu"), torch::Device("cuda:0")}` 分配两个 CPU 线程和一个 GPU 线程。空列表在 CPU 上由调用线程执行。

[`InitialGC`](../../src/include/solver/static/solver.h) 是 `std::map<std::string, torch::Tensor>`。键为根工况名，值为长度等于独立自由度数的一维有限 `float64` 张量。`controller.get_solver().set_initial_guess({{"preload", gc}})` 为根工况 `preload` 设置初值。其余根工况从零位移开始，子工况继承父工况的平衡解。Python 使用根工况名称到初值张量的字典，C 接口使用一一对应的名称数组与张量句柄数组。

`StaticImplicitSolver::m_initial_guess` 保存独立的 CPU 数值副本。每次调用 `set_initial_guess` 整体替换原配置，调用 `set_initial_guess({})` 清空初值。同一求解器后续的每次 `controller.solve()` 均复用当前配置。初值只保存在求解器内存中，`.tfea` 存档和模型哈希均不包含初值。

[`TaskScheduler::run()`](../../src/kernel/solver/task_scheduler.cpp) 依据父索引建立子工况列表，所有根工况先进入就绪队列。工作线程按等待顺序领取当前就绪工况中最早注册的一项。父工况收敛后，子工况从父工况的 CPU 平衡位移开始，按需传到目标设备。父工况未收敛时，调度器逐级跳过后代，其他分支继续执行。

单工作线程由调用线程执行。并行时，调度器记录工作设备的调用方流，为加速设备上的工作线程分配计算流。线程异常时停止分配新任务，所有线程退出后向调用方传递首个异常。

并行求解时，日志用 `[task=route_1_0.06kPa worker=3 device=cuda:0]` 标识工况。编号从 1 开始，对应设备列表中的位置。INFO 记录任务开始、父工况、结束和耗时，DEBUG 记录每次 Newton 迭代。求解结束时，`tasks` 是各线程实际尝试的任务数，`busy_s` 是计算任务及同步设备的累计墙钟秒数，`pool_s` 是线程池从启动到全部线程结束的墙钟秒数。`busy_s / pool_s` 反映线程有任务的时间比例，包含等待线性求解和设备同步的时间。硬件利用率由设备监控工具统计。

收敛后通过 `assembly.gc_to_rgc(result.m_gc)` 查询节点位移。计算应力或内力时，先调用 `assembly.prepare()`，再通过对应组件取值。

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

目标回调执行一次。每个 `StaticSensitivityState` 独立保存 `m_gc` 和 `m_jacobian`，引用本次分析的装配和对应的 `WorkCondition`。C++ 和 Python 的 `state.apply()` 在共享装配上施加该工况并返回只读视图。先读取当前工况的载荷值，再访问下一个状态的装配。`enable_load_gradients(names)` 为指定载荷绑定独立的可微参数，保留原求解结果。分析结束后返回脱离计算图的 CPU 张量。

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
        return (close.m_gc - open.m_gc).square().sum()
             + close.m_jacobian.at("pressure").square().sum();
    });
```

### 伴随计算

[静力灵敏度实现](../../modules/sensitivity/sensitivity_analyzer.cpp) 沿用旧版 Python 的伴随求解流程。以下记约化残差为 R，广义坐标为 GC，设计变量为 x，载荷参数为 p，切线为 K = ∂R/∂GC。内置静力单元与保守载荷沿用对称切线假设。

**载荷 Jacobian** 先施加目标工况并分解刚度 K。分析器为每个选中的载荷复制当前工况的参数，将副本的 `m_values` 设为可求导的叶子张量。对应的载荷通过弱引用读取这份副本。派生量按需由参数和参考几何计算，保留对显式输入的导数。分析器按给定载荷顺序和各个载荷的参数顺序逐列计算残差的 Jacobian 向量积，得到 Rdp，复用刚度分解求解 `K * jacobian = -Rdp`，最后按载荷名切分各列。

**普通灵敏度** 先调用 `apply_design` 绑定设计变量并构建可微装配。每个工况的 GC 成为独立叶张量。联合目标先反传一次，得到直接设计梯度与各工况的位移偏导 LdU。分析器只处理有位移梯度的工况。每次通过 `state.apply()` 恢复目标载荷，在 `NoGradGuard` 下分解该平衡点的刚度 K，求解 `K * W = -LdU`。随后在可微装配上组装残差 R，对 `Wᵀ R` 反传并累加隐式响应。进入下一个工况前释放当前分解。

**Jacobian 灵敏度** 在前向阶段逐工况施加载荷、分解刚度并计算位移 Jacobian。每一步的 GC 和 Jacobian 成为独立叶张量，联合目标只反传一次，得到 Ldx 和 Ldy。单工况直接复用前向刚度分解。多工况前向只保留各步 Jacobian，伴随阶段按需重新组装并分解当前工况的刚度。两条路径同时只持有一份刚度分解。按请求中的载荷顺序遍历各自的 Jacobian 列，每列的残差和切线来自同一次装配。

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
| `src/include/controller.h`、`src/kernel/controller.cpp`           | 装配、设备副本和求解器的生命周期管理及求解入口          |
| `src/include/component.h`、`src/include/energy_provider.h`        | Part 与 Assembly 共用的组件协议、参数基类、能量贡献接口 |
| `src/include/part/`、`src/kernel/part/`                           | Part 定义、几何参数、共享参考单元与面数据               |
| `src/include/assembly/`、`src/kernel/assembly/`                   | Assembly、实例、参考点及装配条件                        |
| `part/elements/dimension3/`                                       | 三维实体单元及积分规则                                  |
| `part/elements/materials/`                                        | 本构接口与具体材料                                      |
| `assembly/loads/`、`assembly/constraints/`、`assembly/boundarys/` | 载荷、运动学约束与边界条件                              |
| `src/include/solver/`、`src/kernel/solver/`                       | 工况调度、稀疏线性求解与静力求解                        |
| [`src/api/`](../../src/api/)                                      | 按模块拆分的 C 接口，处理句柄、张量及错误转换           |
| [`python/torchfea/`](../../python/torchfea/)                      | 基于 ctypes 的 Python 接口与类型声明                    |
| [`modules/topology/`](../../modules/topology/)                    | 加权材料和 FSkew 稳定化能量                             |
| [`modules/compat/`](../../modules/compat/)                        | 旧模型转换                                              |
| [`modules/sensitivity/`](../../modules/sensitivity/)              | 独立的静力灵敏度分析                                    |
| `src/include/serialization/`、`src/kernel/serialization/`         | ZIP 存档、基本字段、具名集合和工况读写                  |
| `example/kernel/`                                                 | 直接调用内核的完整算例                                  |
| `tests/cpp/`                                                      | 单元积分、耦合、组装、工况分支与灵敏度验证              |

`part/`、`assembly/`、`solver/` 和 `serialization/` 分别位于头文件和实现目录下，具体类型采用配对的同名头文件与源文件。共用协议位于 `src/include/`，其中能量贡献的非内联实现位于 `src/kernel/energy_provider.cpp`。

CMake 构建 C++20 静态库 `torchfea_kernel`，链接 LibTorch。扩展模块依赖内核，C 接口与命令行程序按配置链接各模块。C 接口按控制器、求解器、装配、零件、单元、材料、载荷、灵敏度和文件转换划分实现。Python 封装保持相同的初始化、求解与结果查询顺序。

内置实体单元包括 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20。材料包括 `LinearElastic` 和[七种超弹性材料](PYTHON.md#超弹性材料)。`LinearElastic` 采用 Green–Lagrange 应变的 St. Venant–Kirchhoff 能量形式。扩展具体单元时提供自然坐标积分规则与面节点布局，扩展材料时提供能量、应力和切线，扩展载荷时提供作用对象、参数插值和响应，扩展约束时提供自由度依赖、运动学重建及力与切线映射。

### 验证范围

-   [内核测试](../../tests/cpp/) 验证定义快照隔离、编号、插值升阶、积分与装配。曲面测试覆盖 T3、T6、Q4、Q8 的节点顺序和有向体积。例如 C3D15 第一面角点 `0, 2, 1` 对应中点 `8, 7, 6`。
-   [求解器测试](../../tests/cpp/test_static_kernel.cpp) 对照串行和并行工况、初值、线性后端及失败分支。[存档测试](../../tests/cpp/test_archive.cpp) 和 [CLI 测试](../../tests/cli/check_solver.py) 验证模型与结果配对、收敛状态和文件输出。
-   [载荷测试](../../tests/cpp/test_loads.cpp) 和[拓扑模块测试](../../modules/topology/tests/) 验证力、切线、派生量的梯度以及载荷和设计参数的灵敏度。数值对照采用自动微分、解析解或有限差分。
