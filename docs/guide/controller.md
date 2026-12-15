# 控制器、组件和数据的归属

[说明书目录](../README.md) · [完整算例](workflow.md) · [类与方法](../reference/core.md)

模型定义记录拓扑和初始值。组件本体保存当前参数和计算缓存。工况指定本次加载的目标值。

## 定义、参数与本体

| 对象         | 内容                               | 以四面体为例                                                               | 生效阶段                                                      |
| ------------ | ---------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `Definition` | 拓扑、名字、对象间的引用和初始参数 | `PartDefinition` 登记单元块、节点集和面，`C3D4Definition` 记录连接表及材料 | 按定义创建本体时                                              |
| `Parameters` | 具名的 Tensor 输入                 | `PartParameters` 保存原始节点坐标，`NeoHookeanParameters` 保存材料常数     | 本体通过 `set_parameters()` 接收，下次准备计算数据时使用      |
| 组件本体     | 当前参数、父子关系、编号和计算缓存 | `Part` 管理单元和曲面，`Element3D` 计算积分权重和形函数梯度                | `initialize()` 建立对象和编号，`prepare()` 计算随输入变化的量 |

`PressureDefinition` 选定实例和曲面，`WorkCondition` 按载荷名持有 `PressureParameters`。`Assembly.apply()` 插值并持有当前工况，载荷借用这次计算的参数。每个工况可以为同一受压面指定各自的压力。

## 控制器的成员与生命周期

图中的实心菱形表示父对象管理该对象的生命周期，空心菱形表示共享持有，虚线表示借用。下图沿一条实际路径展开，省略了同类的其余子对象。

```mermaid
classDiagram
    FEAController *-- AssemblyDefinition : m_assembly_def
    FEAController o-- Assembly : m_assembly
    FEAController *-- StaticImplicitSolver : m_solver
    StaticSensitivityAnalyzer *-- AssemblyDefinition : m_definition
    StaticSensitivityAnalyzer *-- StaticResult : m_results
    StaticImplicitSolver *-- WorkCondition : steps
    StaticImplicitSolver *-- StaticResult : results
    StaticResult *-- WorkCondition : target
    WorkCondition o-- LoadParameters : by load name
    Assembly o-- Part : m_parts
    Assembly o-- Instance : m_instances
    Instance ..> Part : weak
    Assembly o-- BaseLoad : m_loads
    Assembly *-- WorkCondition : active
    BaseLoad ..> LoadParameters : weak
    Part o-- BaseElement : m_elements
    Part o-- Surface : m_surfaces
    Surface o-- BaseSurface : m_faces
    Element3D --|> BaseElement
    Element3D o-- MaterialsBase : m_materials
    Element3D o-- ElementEnergy : m_energies
```

[控制器](../../src/include/controller.h) 的三个成员分别管理建模输入、工作装配和求解器。[灵敏度模块](sensitivity.md) 从定义和结果独立构造分析器。

| 持有者与成员                    | C++ 存储                           | 使用范围                                                                                    |
| ------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------- |
| `FEAController::m_assembly_def` | `AssemblyDefinition` 值对象        | 控制器的建模输入。子定义常用 `shared_ptr<const T>` 按名称存放，替换其中一个条目保留其他条目 |
| `FEAController::m_assembly`     | `shared_ptr<Assembly>`             | 首次初始化后可用，按名称查到的本体属于这一代装配。重新初始化后从新装配查询                  |
| `FEAController::m_solver`       | `unique_ptr<StaticImplicitSolver>` | 一个控制器独占一个求解器。替换时旧工况树和结果随旧求解器一起释放                            |

装配统一持有 `Part`。两个 `Instance` 可以指向同一 `Part`，分别保留自己的平移、旋转和完整坐标区间。`Instance::m_part` 是弱引用。沿子组件的 `get_parent()` 反向访问时，C++ 通常先对弱引用调用 `lock()`。父级管理子级生命周期，子级借用父级。`Assembly` 位于组件树根，控制器在树外统筹对象的创建和使用。

## 组件继承关系

下图只画直接继承关系。`Component` 提供模型协议，`EnergyProvider` 提供势能、力和切线接口。同一类型可以实现两套协议。

```mermaid
classDiagram
    direction LR
    Component <|-- Assembly
    Component <|-- Part
    Component <|-- Surface
    Component <|-- BaseSurface
    Component <|-- BaseElement
    Component <|-- MaterialsBase
    Component <|-- ElementEnergy
    Component <|-- AssemblyMember
    BaseElement <|-- Element3D
    Element3D <|-- C3D4
    BaseSurface <|-- T3
    AssemblyMember <|-- Instance
    AssemblyMember <|-- ReferencePoint
    AssemblyMember <|-- BaseLoad
    AssemblyMember <|-- BaseConstraint
    AssemblyMember <|-- BaseBoundary
    BaseConstraint <|-- Couple
    BaseLoad <|-- Pressure
    EnergyProvider <|-- BaseElement
    EnergyProvider <|-- Instance
    EnergyProvider <|-- BaseLoad
```

例如 `C3D4` 从 `Element3D` 获得积分与本构计算，从 `BaseElement` 获得块内连接关系和单元计数接口。材料通过成员表挂在单元上。要查材料应先取单元再调用 `get_material()`。完整继承链及各类型自己声明的方法见[类索引](../reference/README.md)。

### 公共方法与数据约定

| 所属类型                         | 方法                                                               | 调用约定                                                                                                                        |
| -------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `ComponentDefinition` 及派生类型 | `add_*`、`create_component()`                                      | 命名注册接受具体子定义，返回最终名称。构造本体时按实际类型创建子组件。通常由控制器完成                                          |
| `ComponentParameters` 与具体参数 | `clone()`、`detached()`                                            | 前者复制 CPU 张量并保留计算图，后者提供分离计算图的初始输入。空参数结构派生自 `EmptyParameters`。载荷快照使用 `detached_copy()` |
| `Component`                      | `get_definition()`、`get_device()`                                 | 查询该本体构建时保留的只读定义和当前计算设备                                                                                    |
| 有工作参数的组件                 | `get_parameters()`、`set_parameters(p_parameters)`                 | 读取独立参数副本。修改副本后显式写回才能影响本体。参数保留张量历史，缓存由后续 `prepare()` 重算                                 |
| `Component`                      | `set_required_DoFs(mask)`、`prepare()`                             | 前者在编号阶段声明或消去坐标，默认保持掩码。后者在计算前构造本层需要的张量                                                      |
| `AssemblyMember`                 | `get_parent()`、`get_rgc_slice()`、`get_num_rgc_dofs()`            | 查装配与分配给自己的 `[begin,end)`。只对其他对象施加作用的组件可以占用零个自由度                                                |
| 各领域组件                       | `shallow_copy(device)`                                             | 返回目标设备上的同类组件。实体和曲面基类另有受保护的同名重载，供派生类填充共用字段                                              |
| `EnergyProvider`                 | `get_potential_energy()`、`get_force()`、`get_force_and_tangent()` | 单元接收零件局部位移，实例和载荷接收装配 RGC。分别得到标量势能、力条目、力与一致切线                                            |

`ForceContribution` 用 `m_indices[n]` 和 `m_values[n]` 表示力条目。`ForceAndTangent` 另含 COO 坐标 `m_indices[2,k]` 和系数 `m_values[k]`。`dense_coo_indices()` 将一个局部稠密块展开，`coo_indices()` 为每个有序节点对创建 3 × 3 块并返回局部块映射。组装时同一坐标的贡献求和。`System` 把力存成一维稠密向量，切线仍用 COO 表示。

相关声明见 [Component](../../src/include/component.h)、[EnergyProvider](../../src/include/energy_provider.h) 和 [Assembly](../../src/include/assembly/assembly.h)。

## FEAController 方法

| C++ 内核                                        | Python 入口                                                   | 作用及对已有对象的影响                                                                           |
| ----------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `FEAController(definition, options)`            | `fe.FEAController(definition, options)`                       | 保存定义并配置求解器。此时可以先注册工况                                                         |
| `get_definition()`                              | `controller.definition`                                       | 编辑后续初始化和存档使用的定义。已有本体继续使用此前的构建结果                                   |
| `has_assembly()`                                | `controller.has_assembly()`                                   | 返回常驻装配的创建状态                                                                           |
| `initialize()`                                  | `controller.initialize()`                                     | 创建 CPU 组件，绑定父子对象，计算自由度编号，清空旧结果并返回新装配                              |
| `get_assembly()`                                | `controller.assembly`                                         | 取得当前常驻装配。显式初始化或首次求解后可用                                                     |
| `get_solver()`、`set_solver(...)`               | `controller.solver`、`controller.set_solver(...)`             | 取得或替换求解器。C++ 通过 `std::move` 转交独占指针                                              |
| `solve(initial_gc)`                             | `controller.solve(gc0=None)`                                  | 使用当前参数，清空上次结果，按设备准备临时装配，返回按注册顺序排列的结果。C++ 初值按根工况名传入 |
| `save_model(path)`、`load_model(path, devices)` | `controller.save_model(path)`、`fe.load_model(path, devices)` | 读写装配定义、求解选项和完整工况树。读取时可指定工作设备                                         |

## 参数更新与重算

| 操作                                       | 保留的数据                       | 需要再次执行的步骤                                                                                                   |
| ------------------------------------------ | -------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 修改某个工况的目标值                       | 零件、实例、编号、材料           | 用新的工况配置求解。Python 可用 `controller.solver.get_step(name).set_load_parameters(load_name, params)`            |
| 按相同节点顺序更新坐标、材料或放置         | 定义和自由度布局                 | 对当前组件 `set_parameters()`，接着 `solve()`。直接查询积分量前先对常驻装配 `prepare()`                              |
| 增删单元、改变节点数、约束、载荷位置或集合 | 控制器中仍适用的定义、选项和工况 | 更新定义，重新 `initialize()`，核对所有工况的载荷名和维度，再求解                                                    |
| 对收敛结果求导                             | 模型定义和各工况结果             | `fe.StaticSensitivityAnalyzer(controller.definition, results)` 接收数值输入，`apply_design` 在定义副本上连接设计张量 |

数值求解关闭梯度记录。控制器从常驻装配创建独立的 CPU 组件并调用 `prepare()`，再按设备迁移张量。相同设备上的线程共享已准备的只读数据，各自持有载荷状态和位移缓冲区。临时装配的生命周期覆盖本次调用。常驻装配上手动准备的缓存由常驻装配自己持有，更新参数后需要重新准备。

在 Python 中保存当前编辑过的节点时，要区分本体与定义。例如在[四面体算例](workflow.md)结束后，下面两行将本体的原始节点同步到下次初始化和存档使用的定义。若还编辑了材料或放置，也要分别更新相应定义。

```python
controller.definition.parts["final_model"].parameters = controller.assembly.get_part("final_model").parameters
controller.save_model(output / "updated.tfea")
```

继续阅读 [自由度与装配](assembly.md)、[工况调度](solver.md) 和 [模型文件与结果](io.md)。
