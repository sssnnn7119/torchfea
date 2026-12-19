# 载荷与工况

[说明书目录](../README.md) · [装配与约束](assembly.md) · [求解与调度](solver.md) · [灵敏度分析](sensitivity.md) · [类与方法](../reference/loads.md)

载荷定义指定作用对象，工况按载荷名称提供参数，载荷组件计算载荷贡献及其切线。对于随动压力，`PressureDefinition` 指定实例和受压面，`PressureParameters` 给出目标压力，`Pressure` 根据当前构型计算等效节点力和切线刚度矩阵。

## 两步加载下的参考点转角及其对力矩的导数

参考点 `rp` 仅保留绕 Y 轴的转动自由度。载荷 `motor` 施加绕 Y 轴的力矩 `M`，`torsion` 在同一自由度上施加转动刚度 `k = 10`，目标转角为零。平衡转角及其对力矩的导数分别为 `θ = M/k` 和 `∂θ/∂M = 1/k`。

```python
import math
import torchfea as fe
from torchfea import loads

controller = fe.FEAController()
definition = controller.definition
definition.add_reference_point(
    fe.ReferencePointDefinition(fe.ReferencePointParameters([0, 0, 0])), "rp"
)
definition.add_boundary(fe.BoundaryConditionRpDefinition("rp", [0, 1, 2, 3, 5]), "hinge")
definition.add_load(loads.MomentDefinition("rp"), "motor")
definition.add_load(loads.PenaltyDofDefinition("rp", 4), "torsion")


def target(name, torque):
    """Create absolute targets for both loads in one step."""
    step = fe.WorkCondition(name)
    step.set_load_parameters("motor", loads.MomentParameters([0, torque, 0]))
    step.set_load_parameters("torsion", loads.PenaltyDofParameters(10, 0.0))
    return step


low = target("low", 0.1)
high = target("high", 0.3)
controller.solver.add_step(low)
controller.solver.add_step(high, parent="low")
low_result, high_result = controller.solve()
assert low_result.converged and high_result.converged
assert math.isclose(high_result.gc[0].item(), 0.03)
```

`low` 和 `high` 是工况名，`motor` 和 `torsion` 是载荷名。每个工况都给出装配中**全部载荷的绝对目标值**。工况 `low` 和 `high` 的目标力矩分别为 0.1 和 0.3，力矩增量为 0.2。

## 继承与持有关系

```mermaid
classDiagram
    direction LR
    AssemblyMember <|-- BaseLoad
    EnergyProvider <|-- BaseLoad
    BaseLoad <|-- Pressure
    BaseLoad <|-- BodyForce
    BaseLoad <|-- ConcentrateForce
    BaseLoad <|-- Moment
    BaseLoad <|-- PenaltyDof
    BaseLoad <|-- SpringRpPoint
    BaseLoad <|-- SpringRpRp
    BaseLoad <|-- PenaltyJoint
    PenaltyJoint <|-- SphericalJoint
    PenaltyJoint <|-- SingleDoFJoint
    BaseLoad <|-- ContactBase
    ContactBase <|-- Contact
    ContactBase <|-- ContactSelf
    Assembly o-- BaseLoad : 按名称持有
    Assembly *-- WorkCondition : 当前增量
    WorkCondition o-- LoadParameters : 按载荷名持有
    BaseLoad ..> LoadParameters : 弱引用
    BaseLoad o-- LoadDefinition : 只读定义
```

-   [`LoadDefinition`](../../src/include/assembly/loads/base.h) 继承 `TaggedDefinition`。`serialize()` 写入类型名，再由具体载荷的 `write_fields()` 保存目标名称、选择方式和搜索配置。`LoadDefinition::deserialize()` 按标签调用对应的 `read_fields()` 恢复定义。`create_component()` 创建对应载荷。
-   `LoadParameters` 继承 `ComponentParameters`。`serialize()` 保存类型名和一维 `float64` 张量 `m_values`。`clone()` 保留计算图，`detached_copy()` 为结果保存独立数值。`WorkCondition` 按名称读写每项载荷的参数，供求解器与结果存档共用。
-   [`WorkCondition`](../../src/include/assembly/work_condition.h) 的 `m_name` 是工况名，`m_load_parameters` 把载荷名映射到 `shared_ptr<const LoadParameters>`。Python 提供 `name`、`load_parameters` 和 `set_load_parameters(name, parameters)`，也可用 `fe.WorkCondition(name, {载荷名: 参数对象})` 一次构造。
-   [`BaseLoad`](../../src/include/assembly/loads/base.h) 通过 `AssemblyMember` 弱引用所属装配，通过 `m_parameters` 弱引用当前生效的参数。每个工作线程有自己的载荷对象和当前工况。`shallow_copy(device)` 为目标设备保留定义和已准备的数据，装配负责绑定所属组件和工况。
-   具体载荷 `X` 对应 `XDefinition` 和 `XParameters`。关节类的定义和参数分别经 `PenaltyJointDefinition`、`PenaltyJointParameters` 继承。接触类分别经 `ContactBaseDefinition`、`ContactBaseParameters` 继承。Python 的全部载荷类见 [`torchfea.loads`](../../python/torchfea/loads/__init__.py)。

## 工况插值与回放

`Assembly::apply(start, target, alpha)` 遍历本装配的载荷。每个载荷从同名参数中取值，调用 `interpolate_parameters()` 产生当前值，装配再把这些参数放到计算设备上并更新弱引用。`alpha` 的范围为 `[0,1]`，根工况的 `start` 在 Python 中为 `None`，在 C++ 中为 `nullptr`。

| 载荷                     | 根工况                                                     | 子工况                         |
| ------------------------ | ---------------------------------------------------------- | ------------------------------ |
| 压力、体力、集中力、力矩 | 从零按 `alpha` 线性增加到目标                              | 从父工况的值线性过渡到目标     |
| `PenaltyDof`             | 刚度从零线性增加，目标位移或转角在整个加载过程中保持给定值 | 刚度和目标分量均从父值线性过渡 |
| 两类弹簧                 | 直接采用目标参数                                           | 同左                           |
| 两类关节、两类接触       | 校验后直接采用目标参数                                     | 同左                           |

下面沿用开头的控制器，在装配上回放半个增量，然后恢复已收敛的状态，读取力矩贡献。

```python
assembly = controller.assembly
assembly.prepare()
assembly.apply(low, high, 0.5)
motor = assembly.get_load("motor")
assert motor.has_parameters()
assert math.isclose(motor.get_parameter_values()[1].item(), 0.2)

assembly.apply(None, high_result.work_condition)
rgc = assembly.gc_to_rgc(high_result.gc)
force = motor.get_force(rgc)
assert force.indices.tolist() == [3, 4, 5]
assert math.isclose(force.values[1].item(), 0.3)
```

`prepare()` 重建几何并清空已绑定工况。直接计算时按 `prepare() → apply() → get_force()` 的顺序操作。`apply()` 只改变当前载荷状态。若要得到中间点的平衡位移，应把该点注册为工况再求解。收敛后，`result.work_condition` 与 `result.gc` 可用于回放该步。

## 共同方法与参数列

| 方法                                         | 用途                                                                                                           |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `get_definition()`、`get_parent()`           | 读取载荷目标和所属装配。`get_rgc_slice()` 返回载荷自身占用的区间，现有载荷都作用在实例或参考点的自由度上       |
| `set_required_DoFs(mask)`                    | C++ 初始化时标记需要参与方程的坐标，后续再由约束和边界消元                                                     |
| `prepare()`                                  | C++ 根据目标缓存参考几何、载荷索引和切线索引。通常由装配统一调用                                               |
| `has_parameters()`、`get_parameter_values()` | 查询工况绑定状态，读取当前展平值的独立副本，顺序与载荷 Jacobian 的列相同                                       |
| `get_potential_energy(rgc)`                  | 计算标量载荷势能项。总势能采用实例能量减去载荷项                                                               |
| `get_force(rgc)`                             | 返回 `ForceContribution`，包含完整坐标下标 `indices[k]` 和对应的力或力矩 `values[k]`                           |
| `get_force_and_tangent(rgc)`                 | 返回 `ForceAndTangent`，同时含有 `force` 及切线的 COO 行列 `indices[2,m]` 和系数 `values[m]`。载荷恒定时 `m=0` |

后三个方法接收整个装配的完整位移向量 `rgc`。返回的是该载荷自身的贡献。装配残差按实例内力减去载荷贡献计算。C++ 的返回结构字段使用 `m_` 前缀，Python 使用表中名称。

下表中的字段顺序就是展平顺序。标量占一列，三维向量按 XYZ 占三列。C++ 参数对象提供每个字段的 `get_字段名()` 和 `set_字段名(value)`，例如 `PressureParameters::get_pressure()` 和 `set_pressure()`。Python 用同名属性读写，例如 `params.pressure`。将参数送入工况后，使用载荷对象的 `get_parameter_values()` 核对当前实际值。

| 载荷                                                                       | 定义构造参数                                                              | 参数字段及形状                              | 生效后列数 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------- | ---------- |
| [`Pressure`](../../src/include/assembly/loads/pressure.h)                  | `instance_name, surface_name`                                             | `pressure`                                  | 1          |
| [`BodyForce`](../../src/include/assembly/loads/body_force.h)               | `instance_name, element_name`                                             | `force_density[3]`                          | 3          |
| [`ConcentrateForce`](../../src/include/assembly/loads/concentrate_force.h) | `rp_name`                                                                 | `force[3]`                                  | 3          |
| [`Moment`](../../src/include/assembly/loads/moment.h)                      | `rp_name`                                                                 | `moment[3]`                                 | 3          |
| [`PenaltyDof`](../../src/include/assembly/loads/penalty_dof.h)             | `obj_name, local_dof, obj_type="auto"`                                    | `k, target`                                 | 2          |
| [`SpringRpPoint`](../../src/include/assembly/loads/spring_rp_point.h)      | `rp_name`                                                                 | `k, [rest_length], point[3]`                | 4 或 5     |
| [`SpringRpRp`](../../src/include/assembly/loads/spring_rp_rp.h)            | `rp_name1, rp_name2`                                                      | `k, [rest_length]`                          | 1 或 2     |
| [`SphericalJoint`](../../src/include/assembly/loads/spherical_joint.h)     | `rp_name1, rp_name2`                                                      | `k, connection_point[3]`                    | 4          |
| [`SingleDoFJoint`](../../src/include/assembly/loads/single_dof_joint.h)    | `rp_name1, rp_name2`                                                      | `k, connection_point[3], free_direction[6]` | 10         |
| [`Contact`](../../src/include/assembly/loads/contact.h)                    | `instance_name1, instance_name2, surface_name1, surface_name2` 及搜索配置 | 下文六个接触参数                            | 6          |
| [`ContactSelf`](../../src/include/assembly/loads/contact_self.h)           | `instance_name, surface_name` 及自接触和搜索配置                          | 同上                                        | 6          |

## 载荷作用对象与力学响应

### 压力和体力

`Pressure` 作用于指定实例上的有向曲面。创建装配时通过弱引用连接到零件的面组，C++ 的 `get_surfaces()` 返回相应的只读共享指针。`prepare()` 从 `Instance::get_nodes()` 读取放置后的参考坐标，合并各面组上的重复节点和切线索引。求值时使用当前变形后的节点，在积分点计算位置和两条切向量。

[压力实现](../../src/kernel/assembly/loads/pressure.cpp)的载荷势能项是 `-pressure × V`。`V` 为位置向量与有向面积向量点积的面积积分除以 3。封闭曲面给出有向体积，开放曲面给出所选面的积分贡献。判断受力方向时先检查零件中的局部面号和方向。`get_force_and_tangent()` 同时计入变形对受压面的影响。

`BodyForce` 作用于实例中的一个三维实体单元块。`prepare()` 调用 `Element3D::get_nodal_volumes()` 取得节点及其分配体积，节点力等于体积乘全局力密度向量。模拟重力时，输入量为体积力密度，需将质量密度和重力加速度相乘并统一单位。该载荷的切线为空。

### 参考点集中力、力矩和单分量惩罚

`ConcentrateForce` 选择参考点前三项平移，`Moment` 选择后三项旋转。它们各自激活整组三个分量，势能项分别为力与平移、力矩与旋转向量的点积。两种载荷在给定工况下都返回恒定的力值和空切线。参考点的单轴运动可通过 `BoundaryConditionRp` 固定其余五个分量来约束。

`PenaltyDof` 作用于一个局部分量。`obj_type` 可取 `"rp"`、`"instance"` 或按名称自动识别的 `"auto"`。参考点分量按 `[Ux, Uy, Uz, Rx, Ry, Rz]` 编号，实例分量按 `3 × 节点局部编号 + 方向编号` 计算。设该分量的当前值为 `q`，返回力为 `k × (target - q)`，载荷切线为 `-k`。因此有限的 `k` 允许相对目标存在偏差，需要严格零位移时可使用[边界条件](assembly.md)。

### 参考点间弹簧与定点弹簧

`SpringRpPoint` 连接参考点和固定的全局坐标 `point`。`SpringRpRp` 连接两个参考点。两类弹簧只使用平移分量。`prepare()` 缓存端点参考位置或其差向量，`get_force()` 按当前轴线和伸长量返回弹簧力，`get_force_and_tangent()` 进一步计入轴线方向变化。

未指定 `rest_length` 时，弹簧根据初始端点位置计算原长，并保留几何量的计算图。`SpringRpRp` 也将负的原长解释为初始距离。`0.0` 表示零原长。

Jacobian 的列顺序与 `LoadParameters.m_values` 一致。定点弹簧在 Python 中使用 `SpringRpPointParameters(k, rest_length, point)`，显式指定原长时列顺序为 `[k, rest_length, x, y, z]`。传入 `SpringRpPointParameters(k, None, point)` 时列顺序为 `[k, x, y, z]`。C 接口用 `NULL` 表示推导原长，C++ 可直接调用 `SpringRpPointParameters(k, {}, point)`。

### 球关节与单自由度关节

[`PenaltyJoint`](../../src/kernel/assembly/loads/penalty_joint.cpp) 连接两个独立参考点，激活双方各 6 个分量。`connection_point` 是参考构型中的全局连接位置。两端分别随参考点平移和转动，得到连接点的两个当前位置。内核在第一个参考点的当前坐标系中计算两者的相对平移和相对转动，拼成长度 6 的向量。`k` 应取有限正值。

-   `SphericalJoint` 的 `_projector()` 取前三项平移，惩罚两连接点分离，允许任意相对转动。
-   `SingleDoFJoint` 的 `_projector()` 保留与 `free_direction` 正交的分量进行惩罚。自由方向是各分量有限且模长大于零的六维向量，先平移、后转动。例如 `[0, 0, 0, 0, 1, 0]` 允许绕第一个端点局部 Y 轴相对转动。`_motion_derivatives()` 提供相对运动的一阶和二阶导数，用于力和切线计算。

### 双面接触与自接触

[`ContactBase`](../../src/include/assembly/loads/contact_base.h) 用 `Side` 记录实例参考节点、RGC 偏移和曲面组的弱引用。`bind_parent()` 连接相应曲面，`Side::prepare()` 读取已放置的参考几何。计算时先从当前节点位置搜索候选面片对，再对双方积分点进行双重积分。候选搜索和活动集合筛选在计算图之外完成，灵敏度反映当前选中面片对的连续响应。

-   `ContactDefinition` 的前两个参数依次是两个实例名，接着是两个曲面名。`Contact` 在这两侧之间搜索。可选参数 `mesh_size=1.0` 为搜索半径的附加长度，`pair_batch_size=256` 限制每批活动面片对的数量。前者取零或正值，后者取正整数。
-   `ContactSelfDefinition` 只需一个实例和一个曲面。`ContactSelf` 在同一侧搜索，每对只计一次。定义中的 `ignore_min_normal=0.5` 和 `ignore_max_normal=1.5` 设定初始构型的法向筛选区间，用于排除邻近表面。`initial_detect_ratio=1.5` 是搜索距离倍数。之后可传入与 `Contact` 相同的 `mesh_size` 和 `pair_batch_size`。搜索半径为 `initial_detect_ratio × penalty_threshold_h + mesh_size`，双面接触使用固定倍数 1.5。

`ContactParameters` 与 `ContactSelfParameters` 都继承 `ContactBaseParameters`。下面给出 [接触积分实现](../../src/kernel/assembly/loads/contact_base.cpp)中六个连续参数的作用和 C++ 默认值。Python 构造时显式提供全部六项。

| 列  | 字段                  | 双面接触 | 自接触 | 作用                                   |
| --- | --------------------- | -------- | ------ | -------------------------------------- |
| 0   | `penalty_distance_f`  | 1e-5     | 1e-5   | 排斥项的乘法系数                       |
| 1   | `penalty_factor_f`    | 40       | 40     | 指数中沿法向的相对位置系数             |
| 2   | `penalty_start_g`     | -0.4     | -0.8   | 两个单位法向的点积从此处开始进入过渡区 |
| 3   | `penalty_end_g`       | -0.85    | -0.85  | 点积下降到该值时法向权重达到 1         |
| 4   | `penalty_threshold_h` | 1.5      | 1.5    | 积分点距离达到该值时距离权重降为零     |
| 5   | `penalty_ratio_h`     | 0.9      | 0.9    | 平滑过渡区宽度与截止距离之比           |

`validate()` 检查六项均为有限值，法向区间满足 `penalty_start_g > penalty_end_g`，截止距离和过渡宽度比例均为正值。以下示例演示按位置构造双面接触，也可按字段名传参。

```python
from torchfea import loads

contact = loads.ContactDefinition("jaw", "workpiece", "inner", "outer", mesh_size=0.5)
parameters = loads.ContactParameters(1e-5, 40, -0.4, -0.85, 1.5, 0.9)
```

## 读取载荷 Jacobian

`Assembly::enable_load_gradients(names)` 是 C++ 分析器使用的入口。它给指定载荷的当前展平值创建独立的可微叶子，按请求的名称顺序返回。Python 直接调用 `get_jacobian()`，返回先按工况名、再按载荷名索引的结果。每个块的行是独立自由度，列是该载荷的展平参数。

```python
analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [high_result])
blocks = analyzer.get_jacobian("high")["high"]
assert blocks["motor"].shape == (1, 3)
assert blocks["torsion"].shape == (1, 2)
assert math.isclose(blocks["motor"][0, 1].item(), 0.1)
```

本例的平衡关系为 `Ry = target + My / k`，因此力矩块的第二列为 `1/k = 0.1`。惩罚项两列依次为 `-My/k² = -0.003` 和 `1`。这也给出了核对自定义载荷参数顺序的方法。更多实例见[载荷测试](../../tests/cpp/test_loads.cpp)与[灵敏度分析](sensitivity.md)。
