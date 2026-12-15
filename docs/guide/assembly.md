# 装配、自由度与约束

[说明书目录](../README.md) · [整体流程](workflow.md) · [零件与单元](part.md) · [载荷与工况](loads.md) · [类与方法](../reference/assembly.md)

`Assembly` 在全局坐标系中确定各实例和参考点的位置，依据运动学约束和边界条件编号独立自由度，并组装平衡残差与切线刚度矩阵。后处理时，`gc_to_rgc()` 根据独立广义位移恢复节点位移和参考点的平移与转动。

## 参考点刚性耦合与自由度分配

模型包含一个 C3D4 单元和一个参考点 `rp`。底面三个节点的平移自由度全部固定，节点 3 通过 `Couple` 与参考点刚性耦合。参考点仅保留绕全局 Y 轴的转动自由度。节点坐标与约束条件见[绑定测试](../../tests/python/test_bindings.py)。

```python
import torchfea as fe

controller = fe.FEAController()
definition = controller.definition
part = fe.PartDefinition(
    fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
)
law = fe.materials.NeoHookeanDefinition(fe.NeoHookeanParameters(0.45, 4.5))
part.add_element(fe.elements.C3D4Definition([[0, 1, 2, 3]], law), "solid")
part.add_node_set([0, 1, 2], "base")
part.add_node_set([3], "tip")
part.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "face")

definition.add_part(part, "P")
definition.add_instance(fe.InstanceDefinition("P"), "ins")
definition.add_reference_point(
    fe.ReferencePointDefinition(fe.ReferencePointParameters([1, 0, 1])), "rp"
)
definition.add_constraint(fe.CoupleDefinition("ins", "tip", "rp"), "tie")
definition.add_boundary(fe.BoundaryConditionDefinition("ins", "base"), "fixed")
definition.add_boundary(fe.BoundaryConditionRpDefinition("rp", [0, 1, 2, 3, 5]), "hinge")
definition.add_load(fe.loads.PressureDefinition("ins", "face"), "load")

assembly = controller.initialize()
assert assembly.get_num_rgc_dofs() == 18
assert assembly.get_num_gc_dofs() == 1
assert assembly.get_free_rgc_indices().tolist() == [16]
```

**RGC** 表示完整广义位移向量，**GC** 表示独立广义位移向量。下标从 0 开始，区间采用左闭右开记法。该模型共有 18 个广义位移分量，其中 14 个由边界条件固定，3 个由刚性耦合确定。唯一的独立分量为参考点绕 Y 轴的转角 `Ry`，对应 `gc[0]` 和 `rgc[16]`。

| RGC 区间   | 含义                     | 数值来源                           |
| ---------- | ------------------------ | ---------------------------------- |
| `[0, 9)`   | 底面 3 个节点的 XYZ 位移 | `fixed` 置零                       |
| `[9, 12)`  | 顶点的 XYZ 位移          | `tie` 根据参考点运动计算           |
| `[12, 15)` | 参考点的 XYZ 平移        | `hinge` 置零                       |
| `[15, 18)` | 参考点的旋转向量         | `Rx` 和 `Rz` 固定，`Ry` 为独立分量 |

节点 3 相对参考点的初始位置向量为 `[-1, 0, 0]`。参考点绕全局 Y 轴转动 `θ` 时，刚性耦合给出的节点位移为 `[1 − cos(θ), 0, sin(θ)]`。下例取 `θ = 0.1 rad`，校验 Z 向位移。

```python
import math

gc = assembly.get_initial_gc()
gc[0] = 0.1
rgc = assembly.gc_to_rgc(gc)
ins = assembly.get_instance("ins")
tip = ins.get_node_rgc_indices([3])
assert math.isclose(rgc[tip][2].item(), math.sin(0.1))
```

## 继承与持有关系

以下继承关系以 C++ 内核为准。Python 的同名对象通过句柄访问内核，方法列表可查 [Assembly 的类型声明](../../python/torchfea/assembly/assembly.pyi)。

```mermaid
classDiagram
    direction LR
    Component <|-- Assembly
    Component <|-- Part
    Component <|-- AssemblyMember
    AssemblyMember <|-- Instance
    AssemblyMember <|-- ReferencePoint
    AssemblyMember <|-- BaseLoad
    AssemblyMember <|-- BaseConstraint
    AssemblyMember <|-- BaseBoundary
    EnergyProvider <|-- Instance
    EnergyProvider <|-- BaseLoad
    BaseConstraint <|-- Couple
    BaseBoundary <|-- BoundaryCondition
    BaseBoundary <|-- BoundaryConditionRp
    Assembly o-- AssemblyDefinition : 只读定义
    Assembly o-- CoordinateLayout : 共享编号
    Assembly o-- Part : 按名称持有
    Assembly o-- AssemblyMember : 分类型按名称持有
    Assembly *-- WorkCondition : 当前工况
    AssemblyMember ..> Assembly : 弱引用
    Instance ..> Part : 弱引用
    Instance o-- CoordinateLayout : 只读编号
```

-   [`AssemblyDefinition`](../../src/include/assembly/assembly.h) 继承 `ComponentDefinition`。六类子定义分别按名称索引，表项类型为 `shared_ptr<const T>`。实例通过零件名定位网格，边界和载荷通过实例名、节点集名、曲面名或参考点名定位目标。
-   `Assembly` 持有独立的定义快照及相应的零件、实例、参考点、载荷、约束和边界。`get_parent()` 在装配根上返回空弱引用。`AssemblyParameters` 是空参数，网格、姿态、材料等连续输入由相应子定义持有。
-   [`AssemblyMember`](../../src/include/component.h) 提供 `get_parent()`、`get_rgc_slice()` 和 `get_num_rgc_dofs()`。后两项描述成员自身占用的区间。刚性耦合约束的区间长度为 0，`get_output_dofs()` 返回受约束节点的从属自由度编号。
-   `Part` 保存可复用的局部网格。两个 `Instance` 可以引用同一 `Part`，各自拥有独立的 RGC 区间和放置参数。`Instance` 与 `BaseLoad` 同时实现 [`EnergyProvider`](../../src/include/energy_provider.h)，装配通过该接口汇总能量、力与切线刚度。

### 子定义注册与组件查询

| 对象   | C++ 定义表               | 注册方法              | 工作装配上的查找方法        |
| ------ | ------------------------ | --------------------- | --------------------------- |
| 零件   | `get_parts()`            | `add_part`            | `get_part(name)`            |
| 实例   | `get_instances()`        | `add_instance`        | `get_instance(name)`        |
| 参考点 | `get_reference_points()` | `add_reference_point` | `get_reference_point(name)` |
| 载荷   | `get_loads()`            | `add_load`            | `get_load(name)`            |
| 约束   | `get_constraints()`      | `add_constraint`      | `get_constraint(name)`      |
| 边界   | `get_boundaries()`       | `add_boundary`        | `get_boundary(name)`        |

`add_*(definition, name)` 返回实际注册名。省略名称时系统按类型生成名称，例如 `Instance_0`。同类名称唯一，实例与参考点还共用坐标对象的名称空间。C++ 的 `set_*(definition_ptr, name)` 可按名插入或替换子定义，`delete_*(name)` 返回布尔值表示删除结果。Python 的 `controller.definition.get_part("P")` 返回零件定义，`controller.assembly.get_part("P")` 返回工作零件，两者分别管理持久输入和本次计算的数值。

`AssemblyDefinition` 按名称保存各组子定义。写入时调用子定义的 `serialize()`，读取时调用对应定义类的 `deserialize()`。更新网格、材料或装配关系时，编辑控制器的定义并重新调用 `controller.initialize()`，随后从新装配获取各子对象。参数的 `clone()` 保留计算图，`detached()` 以独立数值开始。仅调整载荷值时，各工况可复用同一装配。

## 装配初始化、计算准备与设备副本

| 操作                                     | 调用时机                                                           | 作用与输出                                                                                                      |
| ---------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `AssemblyDefinition::create_component()` | C++ 直接从定义构造装配时                                           | 创建子组件并绑定父对象，连接实例与零件、载荷与曲面                                                              |
| `Assembly::initialize()`                 | C++ 创建工作对象后调用。`FEAController::initialize()` 已包含这一步 | 分配自由度编号，排列约束执行顺序，建立边界掩码。此后可以查询切片、转换位移                                      |
| `prepare()`                              | 在当前 CPU 装配上直接计算能量、残差、切线或积分量前                | 依次准备零件、实例、参考点、载荷、约束、边界，分配位移缓冲区，清空此前施加的工况                                |
| `is_prepared()`                          | 需要直接调用装配计算时                                             | 返回装配计算工作区的准备状态。`prepare()` 完成后可调用 `apply()` 切换载荷                                       |
| `shallow_copy(device, share_components)` | C++ 建立设备副本或线程副本时                                       | 保留定义和布局。同设备、已准备且 `share_components=true` 时共享只读子组件。各副本持有自己的载荷对象和位移缓冲区 |
| `apply(start, target, alpha)`            | 直接装配前，或切换载荷增量时                                       | 生成当前工况，将参数绑定至每个载荷，详见[工况插值](loads.md)                                                    |

`create_component()` 返回后，`instance.get_part()` 和 `pressure.get_surfaces()` 已可直接查询。装配先连接实例与零件，再按实例名称和曲面名称绑定压力与接触。独立副本沿用这一顺序。同设备的共享副本只绑定新建的载荷，共享组件保留原父对象。

调用 `controller.solve()` 时，控制器在临时 CPU 副本上自动准备数据，随后按工作设备复制计算张量。`share_components=false` 为各层建立独立组件。灵敏度分析从定义副本构建一份 CPU 装配，依次用 `apply()` 切换工况。只从求解结果恢复节点位移时，可以跳过 `prepare()` 和 `apply()`。

## 自由度编号与查询

[初始化与装配实现](../../src/kernel/assembly/assembly.cpp)按实例、参考点、载荷、约束、边界的顺序分配 RGC 区间，同类按 C++ 名称表顺序排列。实例每个节点占 3 项，包含升阶后的中间节点。每个参考点占 6 项。现有载荷、约束和边界借用已有坐标，自己的区间长度为 0。

编号完成后，实例和载荷用 `set_required_DoFs(mask)` 标记所需分量。装配按驱动依赖排列约束，逆序消去从属分量、保留驱动分量，最后移除边界固定的分量。多个约束写入同一坐标或形成循环依赖时，初始化会报错。

`CoordinateLayout` 的 `m_free` 按 GC 顺序列出 RGC 下标，`m_inverse` 将 RGC 映回 GC，其余坐标对应 `-1`。`m_fixed` 标记边界固定分量，`m_constraint_order` 保存驱动优先的约束名称序列。编号在初始化时确定，切换工况和设备时复用同一份编号。

| 方法                                      | 输入与返回值                                                 | 典型用途                                                   |
| ----------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------- |
| `get_num_rgc_dofs()`、`get_num_gc_dofs()` | 完整长度 `N` 和独立长度 `n`                                  | 分配数组、核对模型约束                                     |
| `get_rgc_slice(name)`                     | 实例名或参考点名，返回 `[start, end)`                        | 截取求解结果中的局部位移。C++ 零参数重载返回整个装配的区间 |
| `get_free_rgc_indices()`                  | 长度 `n` 的下标序列                                          | `gc[i]` 放入 `rgc[free[i]]`                                |
| `get_initial_gc()`                        | 当前设备上的全零 `float64[n]`                                | 构造独立坐标初值                                           |
| `gc_to_rgc(gc)`                           | 同设备 `float64[n]` → `float64[N]`                           | 写入独立坐标、按序展开约束，再把边界固定分量置零           |
| `get_rgc()`                               | 已准备工作区中最近一次求值的完整向量副本。准备前返回全零向量 | 查看当前试算状态。读取收敛结果使用 `gc_to_rgc(result.gc)`  |

## 实例与参考点

### Instance

[`InstanceDefinition(part_name, parameters)`](../../src/include/assembly/instance.h) 指定零件名。`InstanceParameters(translation, rotation)` 的两项都是长度 3 的向量，默认分别为零平移、恒等旋转。旋转向量的方向给出旋转轴，模长是弧度角。`prepare()` 缓存旋转矩阵 `R` 和平移 `t`。对按行保存的节点，放置后的参考坐标为 `X @ R.T + t`。

| 方法                                                                        | 返回值与用途                                                                                                                                                  |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_part()`、`get_shared_part()`                                           | 前者访问绑定零件，后者是 C++ 中锁定弱引用得到的只读共享指针                                                                                                   |
| `get_nodes(indices)`、`get_rotation_matrix()`、`get_translation()`          | 放置后的参考坐标 `[k,3]`、旋转矩阵 `[3,3]` 和平移 `[3]`。省略下标时取全部节点                                                                                 |
| `get_node_rgc_indices(indices)`                                             | 将 `k` 个零件局部节点编号按 XYZ 展开成 `[3k]` 的全局 RGC 下标                                                                                                 |
| `get_element_rgc_indices(name)`、`get_element_gc_indices(name)`             | 按单元连接顺序返回 `[单元数, 每单元节点数, 3]` 的编号。C++ 使用 `ElementDofs`，Python 返回整数张量。编号 `-1` 表示该分量没有独立的 GC 编号，其位移由 RGC 确定 |
| `get_local_displacement(rgc)`                                               | 截取实例区间，将全局位移按行右乘 `R`，返回零件局部的展平向量。用于单元应力、能量等计算                                                                        |
| `set_required_DoFs(mask)`、`set_surface_dofs(name, mask)`                   | C++ 在当前实例的掩码区间内，分别按零件单元和指定曲面标记所需自由度                                                                                            |
| `get_potential_energy(rgc)`、`get_force(rgc)`、`get_force_and_tangent(rgc)` | 根据局部位移计算单元响应。力和切线旋转回全局坐标并加上实例编号偏移                                                                                            |

### ReferencePoint

[`ReferencePointDefinition`](../../src/include/assembly/reference_point.h) 使用 `ReferencePointParameters(node)` 指定全局初始坐标 `[3]`。`prepare()` 将位置准备成双精度张量。`get_node()` 返回该初始位置，`get_translation_indices()` 返回前三个平移分量的全局 RGC 下标。位移区间按 `[Ux, Uy, Uz, Rx, Ry, Rz]` 排列。参考点的固定、激活和载荷作用分别由边界、约束及载荷决定。

## 运动学约束与边界条件

[`BaseConstraint`](../../src/include/assembly/constraints/base.h) 负责驱动与从属自由度之间的映射。`build_dofs()` 解析目标，`get_input_dofs()` 和 `get_output_dofs()` 返回两组 RGC 编号，`prepare()` 将编号转成张量。`set_required_DoFs()` 保留输入、消去输出。每个具体约束的定义和参数分别派生自 `ConstraintDefinition`、`ConstraintParameters`。

[`CoupleDefinition(instance_name, node_set_name, rp_name)`](../../src/include/assembly/constraints/couple.h) 定义节点集与参考点之间的刚性耦合关系。`CoupleParameters` 为空。C++ 的 `Couple::get_offsets()` 给出各节点相对参考点的初始向量 `d`，形状为 `[节点数,3]`。`modify_RGC()` 根据参考点平移 `u` 和转动矩阵 `Q` 计算节点位移，按列向量记为 `u + (Q - I)d`。`modify_R_K()` 在逆序消元时把节点力和切线映射回参考点，同时计入转动二阶导数产生的几何项。

[`BaseBoundary`](../../src/include/assembly/boundarys/base.h) 表示零位移条件。`build_dofs()` 收集目标，`get_output_dofs()` 返回固定的 RGC 下标，`set_required_DoFs()` 将其从 GC 中去除。两类边界的定义继承 `BoundaryDefinition`，对应的 `BoundaryConditionParameters`、`BoundaryConditionRpParameters` 继承空的 `BoundaryParameters`。

| 定义                                                                                                                                 | 目标       | 默认固定的分量                      |
| ------------------------------------------------------------------------------------------------------------------------------------ | ---------- | ----------------------------------- |
| [`BoundaryConditionDefinition(instance_name, node_set_name, components)`](../../src/include/assembly/boundarys/boundary_condition.h) | 实例节点集 | `[0,1,2]`，对应 XYZ 位移            |
| [`BoundaryConditionRpDefinition(rp_name, components)`](../../src/include/assembly/boundarys/boundary_condition_rp.h)                 | 参考点     | `[0,1,2,3,4,5]`，对应三平移和三转动 |

## 平衡状态下的残差与切线刚度矩阵

工况 `press` 在曲面 `face` 上施加大小为 0.01 的压力。收敛后，`gc_to_rgc(result.gc)` 恢复完整广义位移，用于提取参考点转角和计算节点当前坐标。组装残差和切线刚度矩阵前，`prepare()` 准备参考几何数据，`apply()` 恢复该工况的载荷。

```python
step = fe.WorkCondition("press", {"load": fe.PressureParameters(0.01)})
controller.solver.add_step(step)
result = controller.solve()[0]
assert result.converged
rgc = assembly.gc_to_rgc(result.gc)
start, end = assembly.get_rgc_slice("rp")
rotation_y = rgc[start + 4]
node_ids = ins.get_node_rgc_indices([0, 1, 2, 3])
current_nodes = ins.get_nodes() + rgc[node_ids].reshape(-1, 3)

assembly.prepare()
assembly.apply(None, result.work_condition)
system = assembly.assemble_gc_system(result.gc)
assert system.force.shape == (1,)
assert system.stiffness.shape == (1, 1)
```

下表中各方法的输入均为独立广义位移 **GC**。方法名中的 `gc` 和 `rgc` 分别表示输出采用独立坐标和完整坐标。实例及载荷的 `get_force()` 方法接收完整广义位移 **RGC**。

| 方法                         | 结果                                                                        |
| ---------------------------- | --------------------------------------------------------------------------- |
| `total_potential_energy(gc)` | 标量，实例能量之和减去各载荷返回的势能项                                    |
| `assemble_rgc_force(gc)`     | 长度 `N` 的完整残差，汇总实例内力并减去载荷贡献，保留固定和从属坐标上的分量 |
| `assemble_gc_force(gc)`      | 长度 `n` 的平衡残差，经过边界和约束消元，适合检查收敛                       |
| `assemble_rgc_system(gc)`    | 完整残差和 `N × N` 切线                                                     |
| `assemble_gc_system(gc)`     | 独立坐标残差和 `n × n` 切线，供求解器使用                                   |

C++ 的 `System` 保存 `m_force`、`m_indices[2,k]` 和 `m_values[k]`。切线采用 COO 格式，同一行列可以出现多次。Python [`System`](../../python/torchfea/assembly/assembly.py) 分别用 `force`、`indices`、`values` 访问这些数据，`stiffness` 返回合并重复项后的稀疏张量。各载荷的力与切线计算见[载荷与工况](loads.md)，载荷增量与收敛判据见[静力求解与工况调度](solver.md)。
