# 工况、载荷与接触 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/loads.md)

载荷定义指定作用对象。工况中的 `LoadParameters.m_values` 提供载荷 Jacobian 的全部列，列顺序与展平参数一致。弹簧省略原长时，本体从几何推导原长并保留计算图。

| 职责                                 | 类型                                                                                                                                                                                        |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 指定名称下全部载荷的目标值或当前插值 | [`WorkCondition`](loads.md#workcondition)                                                                                                                                                   |
| 从工况借用参数的载荷接口             | [`BaseLoad`](loads.md#baseload) · [`LoadDefinition::Registration`](loads.md#loaddefinitionregistration)                                                                                     |
| 载荷                                 | [`LoadDefinition`](loads.md#loaddefinition) · [`LoadParameters`](loads.md#loadparameters)                                                                                                   |
| 随动面压力                           | [`Pressure`](loads.md#pressure) · [`PressureDefinition`](loads.md#pressuredefinition) · [`PressureParameters`](loads.md#pressureparameters)                                                 |
| 单元块上的体力密度                   | [`BodyForce`](loads.md#bodyforce) · [`BodyForceDefinition`](loads.md#bodyforcedefinition) · [`BodyForceParameters`](loads.md#bodyforceparameters)                                           |
| 参考点集中力                         | [`ConcentrateForce`](loads.md#concentrateforce) · [`ConcentrateForceDefinition`](loads.md#concentrateforcedefinition) · [`ConcentrateForceParameters`](loads.md#concentrateforceparameters) |
| 参考点力矩                           | [`Moment`](loads.md#moment) · [`MomentDefinition`](loads.md#momentdefinition) · [`MomentParameters`](loads.md#momentparameters)                                                             |
| 参考点与空间点之间的弹簧             | [`SpringRpPoint`](loads.md#springrppoint) · [`SpringRpPointDefinition`](loads.md#springrppointdefinition) · [`SpringRpPointParameters`](loads.md#springrppointparameters)                   |
| 两个参考点之间的弹簧                 | [`SpringRpRp`](loads.md#springrprp) · [`SpringRpRpDefinition`](loads.md#springrprpdefinition) · [`SpringRpRpParameters`](loads.md#springrprpparameters)                                     |
| 指定自由度的目标值罚项               | [`PenaltyDof`](loads.md#penaltydof) · [`PenaltyDofDefinition`](loads.md#penaltydofdefinition) · [`PenaltyDofParameters`](loads.md#penaltydofparameters)                                     |
| 两参考点关节的共同运动学             | [`PenaltyJoint`](loads.md#penaltyjoint) · [`PenaltyJointDefinition`](loads.md#penaltyjointdefinition) · [`PenaltyJointParameters`](loads.md#penaltyjointparameters)                         |
| 保留相对转动的球铰                   | [`SphericalJoint`](loads.md#sphericaljoint) · [`SphericalJointDefinition`](loads.md#sphericaljointdefinition) · [`SphericalJointParameters`](loads.md#sphericaljointparameters)             |
| 指定一个自由方向的关节               | [`SingleDoFJoint`](loads.md#singledofjoint) · [`SingleDoFJointDefinition`](loads.md#singledofjointdefinition) · [`SingleDoFJointParameters`](loads.md#singledofjointparameters)             |
| 接触搜索、面绑定与罚项计算           | [`ContactBase`](loads.md#contactbase) · [`ContactBaseDefinition`](loads.md#contactbasedefinition) · [`ContactBaseParameters`](loads.md#contactbaseparameters)                               |
| 接触一侧的全局偏移与面组引用         | [`ContactBase::Side`](loads.md#contactbaseside)                                                                                                                                             |
| 两个曲面间的接触                     | [`Contact`](loads.md#contact) · [`ContactDefinition`](loads.md#contactdefinition) · [`ContactParameters`](loads.md#contactparameters)                                                       |
| 单个曲面上的自接触                   | [`ContactSelf`](loads.md#contactself) · [`ContactSelfDefinition`](loads.md#contactselfdefinition) · [`ContactSelfParameters`](loads.md#contactselfparameters)                               |

## 类型与成员

### WorkCondition

[C++ 声明](../../src/include/assembly/work_condition.h#L12) · [Python 类型](../../python/torchfea/assembly/work_condition.pyi#L3)

-   值成员　`m_name`
-   共享持有　`m_load_parameters` → `LoadParameters`

| 方法                                                                   | 作用                              |
| ---------------------------------------------------------------------- | --------------------------------- |
| [`detached_copy()`](../../src/include/assembly/work_condition.h#L19)   | 复制每项载荷的参数为独立 CPU 快照 |
| [`serialize(p_out)`](../../src/include/assembly/work_condition.h#L23)  | 写入工况名和完整载荷参数表        |
| [`deserialize(p_in)`](../../src/include/assembly/work_condition.h#L28) | 从求解器或结果存档中恢复工况      |

### BaseLoad

[C++ 声明](../../src/include/assembly/loads/base.h#L140) · [Python 类型](../../python/torchfea/loads/base.pyi#L13) · 继承 [`AssemblyMember`](core.md#assemblymember)、[`EnergyProvider`](core.md#energyprovider)

-   弱引用　`m_parameters` → `LoadParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`interpolate_parameters`

| 方法与访问范围                                                           | 作用                             |
| ------------------------------------------------------------------------ | -------------------------------- |
| [`has_parameters()`](../../src/include/assembly/loads/base.h#L161)       | 查询当前工况的参数绑定状态       |
| [`get_parameter_values()`](../../src/include/assembly/loads/base.h#L165) | 复制当前工况已绑定的一维参数向量 |
| 受保护 · [`_get_values()`](../../src/include/assembly/loads/base.h#L183) | 借用当前载荷的展平工作参数       |

### LoadDefinition::Registration

[C++ 声明](../../src/include/assembly/loads/base.h#L126)

载荷定义的字段读取函数和对应参数记录的构造函数。

-   值成员　`m_read_fields`、`m_create_parameters`

### LoadDefinition

[C++ 声明](../../src/include/assembly/loads/base.h#L90) · [Python 类型](../../python/torchfea/loads/base.pyi#L11) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`deserialize`、`register_type`、`_registry`

### LoadParameters

[C++ 声明](../../src/include/assembly/loads/base.h#L18) · [Python 类型](../../python/torchfea/loads/base.pyi#L10) · 继承 [`ComponentParameters`](core.md#componentparameters)

-   张量　`m_values`
-   [通用方法](README.md#通用方法)　`detached_copy`、`get_type`、`check_values`、`serialize`、`deserialize`

| 方法与访问范围                                                                                              | 作用                                     |
| ----------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| 受保护 · [`_check_values(p_count, p_optional_length)`](../../src/include/assembly/loads/base.h#L68)         | 校验双精度向量的维度、必需分量和可选原长 |
| 受保护 · [`_pack(p_fields, p_optional_last)`](../../src/include/assembly/loads/base.h#L73)                  | 将具名字段按规定顺序打包为一维张量       |
| 受保护 · [`_get_field(p_start, p_count)`](../../src/include/assembly/loads/base.h#L79)                      | 读取展平向量中指定区间的独立副本         |
| 受保护 · [`_set_field(p_start, p_count, p_value, p_required)`](../../src/include/assembly/loads/base.h#L86) | 更新展平向量中对应字段                   |

### Pressure

[C++ 声明](../../src/include/assembly/loads/pressure.h#L96) · [Python 类型](../../python/torchfea/loads/pressure.pyi#L17) · 继承 [`BaseLoad`](loads.md#baseload)

-   弱引用　`m_surfaces` → `BaseSurface`
-   张量　`m_reference`、`m_force_indices`、`m_index_force_coalesce`、`m_tangent_indices`、`m_index_matrix_coalesce`
-   共享持有　`m_definition` → `PressureDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`set_required_DoFs`、`get_definition`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`interpolate_parameters`

| 方法与访问范围                                                                           | 作用                                       |
| ---------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`get_surfaces()`](../../src/include/assembly/loads/pressure.h#L124)                     | 读取当前关联的面插值组                     |
| 私有 · [`_frames(p_rgc)`](../../src/include/assembly/loads/pressure.h#L180)              | 由面节点和形函数计算随动压力使用的局部几何 |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/assembly/loads/pressure.h#L188) | 按调用方需要计算力或同时计算力与切线       |
| 私有 · [`bind_parent(p_parent)`](../../src/include/assembly/loads/pressure.h#L192)       | 保存指向父组件的弱引用，并按需连接下级组件 |

### PressureDefinition

[C++ 声明](../../src/include/assembly/loads/pressure.h#L53) · [Python 类型](../../python/torchfea/loads/pressure.pyi#L12) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`PressureDefinition(p_instance_name, p_surface_name)`](../../src/include/assembly/loads/pressure.h#L70)
-   值成员　`m_instance_name`、`m_surface_name`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### PressureParameters

[C++ 声明](../../src/include/assembly/loads/pressure.h#L17) · [Python 类型](../../python/torchfea/loads/pressure.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`PressureParameters(p_pressure)`](../../src/include/assembly/loads/pressure.h#L32)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                          | 作用                   |
| ----------------------------------------------------------------------------- | ---------------------- |
| [`get_pressure()`](../../src/include/assembly/loads/pressure.h#L35)           | 读取标量压力的张量副本 |
| [`set_pressure(p_pressure)`](../../src/include/assembly/loads/pressure.h#L38) | 更新标量压力           |

### BodyForce

[C++ 声明](../../src/include/assembly/loads/body_force.h#L96) · [Python 类型](../../python/torchfea/loads/body_force.pyi#L17) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`、`m_volume`、`m_reference`
-   共享持有　`m_definition` → `BodyForceDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`、`set_required_DoFs`、`get_definition`

### BodyForceDefinition

[C++ 声明](../../src/include/assembly/loads/body_force.h#L52) · [Python 类型](../../python/torchfea/loads/body_force.pyi#L12) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`BodyForceDefinition(p_instance_name, p_element_name)`](../../src/include/assembly/loads/body_force.h#L69)
-   值成员　`m_instance_name`、`m_element_name`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### BodyForceParameters

[C++ 声明](../../src/include/assembly/loads/body_force.h#L12) · [Python 类型](../../python/torchfea/loads/body_force.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`BodyForceParameters(p_force_density)`](../../src/include/assembly/loads/body_force.h#L27)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                                      | 作用                   |
| ----------------------------------------------------------------------------------------- | ---------------------- |
| [`get_force_density()`](../../src/include/assembly/loads/body_force.h#L34)                | 读取体力密度的张量副本 |
| [`set_force_density(p_force_density)`](../../src/include/assembly/loads/body_force.h#L37) | 更新体力密度           |

### ConcentrateForce

[C++ 声明](../../src/include/assembly/loads/concentrate_force.h#L86) · [Python 类型](../../python/torchfea/loads/concentrate_force.pyi#L16) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`
-   共享持有　`m_definition` → `ConcentrateForceDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`、`set_required_DoFs`、`get_definition`

### ConcentrateForceDefinition

[C++ 声明](../../src/include/assembly/loads/concentrate_force.h#L48) · [Python 类型](../../python/torchfea/loads/concentrate_force.pyi#L12) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`ConcentrateForceDefinition(p_rp_name)`](../../src/include/assembly/loads/concentrate_force.h#L63)
-   值成员　`m_rp_name`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### ConcentrateForceParameters

[C++ 声明](../../src/include/assembly/loads/concentrate_force.h#L12) · [Python 类型](../../python/torchfea/loads/concentrate_force.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`ConcentrateForceParameters(p_force)`](../../src/include/assembly/loads/concentrate_force.h#L27)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                             | 作用             |
| -------------------------------------------------------------------------------- | ---------------- |
| [`get_force()`](../../src/include/assembly/loads/concentrate_force.h#L30)        | 读取集中力三分量 |
| [`set_force(p_force)`](../../src/include/assembly/loads/concentrate_force.h#L33) | 更新集中力三分量 |

### Moment

[C++ 声明](../../src/include/assembly/loads/moment.h#L86) · [Python 类型](../../python/torchfea/loads/moment.pyi#L16) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`
-   共享持有　`m_definition` → `MomentDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`、`set_required_DoFs`、`get_definition`

### MomentDefinition

[C++ 声明](../../src/include/assembly/loads/moment.h#L48) · [Python 类型](../../python/torchfea/loads/moment.pyi#L12) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`MomentDefinition(p_rp_name)`](../../src/include/assembly/loads/moment.h#L63)
-   值成员　`m_rp_name`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### MomentParameters

[C++ 声明](../../src/include/assembly/loads/moment.h#L12) · [Python 类型](../../python/torchfea/loads/moment.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`MomentParameters(p_moment)`](../../src/include/assembly/loads/moment.h#L27)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                    | 作用                     |
| ----------------------------------------------------------------------- | ------------------------ |
| [`get_moment()`](../../src/include/assembly/loads/moment.h#L30)         | 读取力矩三分量的张量副本 |
| [`set_moment(p_moment)`](../../src/include/assembly/loads/moment.h#L33) | 更新力矩三分量           |

### SpringRpPoint

[C++ 声明](../../src/include/assembly/loads/spring_rp_point.h#L119) · [Python 类型](../../python/torchfea/loads/spring_rp_point.pyi#L20) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`、`m_reference`、`m_tangent_indices`
-   共享持有　`m_definition` → `SpringRpPointDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_required_DoFs`、`get_definition`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`

| 方法与访问范围                                                                                  | 作用                                               |
| ----------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 私有 · [`_separation(p_rgc)`](../../src/include/assembly/loads/spring_rp_point.h#L201)          | 由当前位移计算两端点间的相对向量                   |
| 私有 · [`_rest_length(p_values)`](../../src/include/assembly/loads/spring_rp_point.h#L181)      | 读取显式原长或根据参考几何推导原长，保留几何计算图 |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/assembly/loads/spring_rp_point.h#L208) | 按调用方需要计算力或同时计算力与切线               |

### SpringRpPointDefinition

[C++ 声明](../../src/include/assembly/loads/spring_rp_point.h#L81) · [Python 类型](../../python/torchfea/loads/spring_rp_point.pyi#L16) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`SpringRpPointDefinition(p_rp_name)`](../../src/include/assembly/loads/spring_rp_point.h#L96)
-   值成员　`m_rp_name`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### SpringRpPointParameters

[C++ 声明](../../src/include/assembly/loads/spring_rp_point.h#L12) · [Python 类型](../../python/torchfea/loads/spring_rp_point.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   C++ 构造　[`SpringRpPointParameters(p_k, p_rest_length, p_point)`](../../src/include/assembly/loads/spring_rp_point.h#L32)。第二个参数传入 `{}` 时根据初始几何推导原长。
-   Python 构造　`SpringRpPointParameters(k, rest_length, point)`。传入 `None` 时根据初始几何推导原长。
-   Jacobian 列顺序　指定原长时为 `[k, rest_length, x, y, z]`，推导原长时为 `[k, x, y, z]`。
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                                       | 作用                       |
| ------------------------------------------------------------------------------------------ | -------------------------- |
| [`get_k()`](../../src/include/assembly/loads/spring_rp_point.h#L46)                        | 读取刚度系数的张量副本     |
| [`set_k(p_k)`](../../src/include/assembly/loads/spring_rp_point.h#L49)                     | 更新刚度系数               |
| [`get_point()`](../../src/include/assembly/loads/spring_rp_point.h#L61)                    | 读取空间端点坐标的张量副本 |
| [`set_point(p_point)`](../../src/include/assembly/loads/spring_rp_point.h#L64)             | 更新空间端点坐标           |
| [`get_rest_length()`](../../src/include/assembly/loads/spring_rp_point.h#L52)              | 读取弹簧原长的张量副本     |
| [`set_rest_length(p_rest_length)`](../../src/include/assembly/loads/spring_rp_point.h#L58) | 更新弹簧原长               |

### SpringRpRp

[C++ 声明](../../src/include/assembly/loads/spring_rp_rp.h#L102) · [Python 类型](../../python/torchfea/loads/spring_rp_rp.pyi#L20) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`、`m_reference`、`m_tangent_indices`
-   共享持有　`m_definition` → `SpringRpRpDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_required_DoFs`、`get_definition`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`

| 方法与访问范围                                                                               | 作用                                               |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 私有 · [`_separation(p_rgc)`](../../src/include/assembly/loads/spring_rp_rp.h#L185)          | 由当前位移计算两端点间的相对向量                   |
| 私有 · [`_rest_length(p_values)`](../../src/include/assembly/loads/spring_rp_rp.h#L165)      | 读取显式原长或根据参考几何推导原长，保留几何计算图 |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/assembly/loads/spring_rp_rp.h#L192) | 按调用方需要计算力或同时计算力与切线               |

### SpringRpRpDefinition

[C++ 声明](../../src/include/assembly/loads/spring_rp_rp.h#L58) · [Python 类型](../../python/torchfea/loads/spring_rp_rp.pyi#L15) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`SpringRpRpDefinition(p_rp_name1, p_rp_name2)`](../../src/include/assembly/loads/spring_rp_rp.h#L75)
-   值成员　`m_rp_name1`、`m_rp_name2`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### SpringRpRpParameters

[C++ 声明](../../src/include/assembly/loads/spring_rp_rp.h#L12) · [Python 类型](../../python/torchfea/loads/spring_rp_rp.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`SpringRpRpParameters(p_k, p_rest_length)`](../../src/include/assembly/loads/spring_rp_rp.h#L28)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                                    | 作用                   |
| --------------------------------------------------------------------------------------- | ---------------------- |
| [`get_k()`](../../src/include/assembly/loads/spring_rp_rp.h#L34)                        | 读取刚度系数的张量副本 |
| [`set_k(p_k)`](../../src/include/assembly/loads/spring_rp_rp.h#L37)                     | 更新刚度系数           |
| [`get_rest_length()`](../../src/include/assembly/loads/spring_rp_rp.h#L40)              | 读取弹簧原长的张量副本 |
| [`set_rest_length(p_rest_length)`](../../src/include/assembly/loads/spring_rp_rp.h#L43) | 更新弹簧原长           |

### PenaltyDof

[C++ 声明](../../src/include/assembly/loads/penalty_dof.h#L105) · [Python 类型](../../python/torchfea/loads/penalty_dof.pyi#L21) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_force_indices`
-   共享持有　`m_definition` → `PenaltyDofDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`、`set_required_DoFs`、`get_definition`

| 方法与访问范围                                                               | 作用                               |
| ---------------------------------------------------------------------------- | ---------------------------------- |
| 私有 · [`_get_index()`](../../src/include/assembly/loads/penalty_dof.h#L171) | 将指定对象的局部分量转换为全局索引 |

### PenaltyDofDefinition

[C++ 声明](../../src/include/assembly/loads/penalty_dof.h#L58) · [Python 类型](../../python/torchfea/loads/penalty_dof.pyi#L13) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   构造　[`PenaltyDofDefinition(p_obj_name, p_local_dof, p_obj_type)`](../../src/include/assembly/loads/penalty_dof.h#L77)
-   值成员　`m_obj_name`、`m_local_dof`、`m_obj_type`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### PenaltyDofParameters

[C++ 声明](../../src/include/assembly/loads/penalty_dof.h#L12) · [Python 类型](../../python/torchfea/loads/penalty_dof.pyi#L8) · 继承 [`LoadParameters`](loads.md#loadparameters)

-   构造　[`PenaltyDofParameters(p_k, p_target)`](../../src/include/assembly/loads/penalty_dof.h#L28)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                         | 作用                     |
| ---------------------------------------------------------------------------- | ------------------------ |
| [`get_k()`](../../src/include/assembly/loads/penalty_dof.h#L34)              | 读取刚度系数的张量副本   |
| [`set_k(p_k)`](../../src/include/assembly/loads/penalty_dof.h#L37)           | 更新刚度系数             |
| [`get_target()`](../../src/include/assembly/loads/penalty_dof.h#L40)         | 读取目标分量值的张量副本 |
| [`set_target(p_target)`](../../src/include/assembly/loads/penalty_dof.h#L43) | 更新目标分量值           |

### PenaltyJoint

[C++ 声明](../../src/include/assembly/loads/penalty_joint.h#L40) · [Python 类型](../../python/torchfea/loads/penalty_joint.pyi#L16) · 继承 [`BaseLoad`](loads.md#baseload)

-   张量　`m_node1`、`m_node2`、`m_force_indices`、`m_tangent_indices`
-   [通用方法](README.md#通用方法)　`set_required_DoFs`、`get_definition`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`

| 方法与访问范围                                                                                      | 作用                                 |
| --------------------------------------------------------------------------------------------------- | ------------------------------------ |
| [`_projector()`](../../src/include/assembly/loads/penalty_joint.h#L92)                              | 生成当前关节的运动约束投影矩阵       |
| 私有 · [`_motion_derivatives(p_coordinates)`](../../src/include/assembly/loads/penalty_joint.h#L99) | 计算关节运动量及旋转导数             |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/assembly/loads/penalty_joint.h#L108)       | 按调用方需要计算力或同时计算力与切线 |

### PenaltyJointDefinition

[C++ 声明](../../src/include/assembly/loads/penalty_joint.h#L31) · [Python 类型](../../python/torchfea/loads/penalty_joint.pyi#L11) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   值成员　`m_rp_name1`、`m_rp_name2`

### PenaltyJointParameters

[C++ 声明](../../src/include/assembly/loads/penalty_joint.h#L10) · [Python 类型](../../python/torchfea/loads/penalty_joint.pyi#L6) · 继承 [`LoadParameters`](loads.md#loadparameters)

| 方法                                                                                               | 作用                     |
| -------------------------------------------------------------------------------------------------- | ------------------------ |
| [`get_k()`](../../src/include/assembly/loads/penalty_joint.h#L15)                                  | 读取刚度系数的张量副本   |
| [`set_k(p_k)`](../../src/include/assembly/loads/penalty_joint.h#L18)                               | 更新刚度系数             |
| [`get_connection_point()`](../../src/include/assembly/loads/penalty_joint.h#L21)                   | 读取关节连接点的张量副本 |
| [`set_connection_point(p_connection_point)`](../../src/include/assembly/loads/penalty_joint.h#L24) | 更新关节连接点           |

### SphericalJoint

[C++ 声明](../../src/include/assembly/loads/spherical_joint.h#L88) · [Python 类型](../../python/torchfea/loads/spherical_joint.pyi#L12) · 继承 [`PenaltyJoint`](loads.md#penaltyjoint)

-   共享持有　`m_definition` → `SphericalJointDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_definition`

| 方法                                                                      | 作用                           |
| ------------------------------------------------------------------------- | ------------------------------ |
| [`_projector()`](../../src/include/assembly/loads/spherical_joint.h#L112) | 生成当前关节的运动约束投影矩阵 |

### SphericalJointDefinition

[C++ 声明](../../src/include/assembly/loads/spherical_joint.h#L46) · [Python 类型](../../python/torchfea/loads/spherical_joint.pyi#L9) · 继承 [`PenaltyJointDefinition`](loads.md#penaltyjointdefinition)

-   构造　[`SphericalJointDefinition(p_rp_name1, p_rp_name2)`](../../src/include/assembly/loads/spherical_joint.h#L61)
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### SphericalJointParameters

[C++ 声明](../../src/include/assembly/loads/spherical_joint.h#L12) · [Python 类型](../../python/torchfea/loads/spherical_joint.pyi#L6) · 继承 [`PenaltyJointParameters`](loads.md#penaltyjointparameters)

-   构造　[`SphericalJointParameters(p_k, p_connection_point)`](../../src/include/assembly/loads/spherical_joint.h#L28)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

### SingleDoFJoint

[C++ 声明](../../src/include/assembly/loads/single_dof_joint.h#L96) · [Python 类型](../../python/torchfea/loads/single_dof_joint.pyi#L17) · 继承 [`PenaltyJoint`](loads.md#penaltyjoint)

-   共享持有　`m_definition` → `SingleDoFJointDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`get_definition`

| 方法                                                                       | 作用                           |
| -------------------------------------------------------------------------- | ------------------------------ |
| [`_projector()`](../../src/include/assembly/loads/single_dof_joint.h#L120) | 生成当前关节的运动约束投影矩阵 |

### SingleDoFJointDefinition

[C++ 声明](../../src/include/assembly/loads/single_dof_joint.h#L54) · [Python 类型](../../python/torchfea/loads/single_dof_joint.pyi#L14) · 继承 [`PenaltyJointDefinition`](loads.md#penaltyjointdefinition)

-   构造　[`SingleDoFJointDefinition(p_rp_name1, p_rp_name2)`](../../src/include/assembly/loads/single_dof_joint.h#L69)
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### SingleDoFJointParameters

[C++ 声明](../../src/include/assembly/loads/single_dof_joint.h#L12) · [Python 类型](../../python/torchfea/loads/single_dof_joint.pyi#L8) · 继承 [`PenaltyJointParameters`](loads.md#penaltyjointparameters)

-   构造　[`SingleDoFJointParameters(p_k, p_connection_point, p_free_direction)`](../../src/include/assembly/loads/single_dof_joint.h#L29)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

| 方法                                                                                              | 作用                       |
| ------------------------------------------------------------------------------------------------- | -------------------------- |
| [`get_free_direction()`](../../src/include/assembly/loads/single_dof_joint.h#L36)                 | 读取六维自由方向的张量副本 |
| [`set_free_direction(p_free_direction)`](../../src/include/assembly/loads/single_dof_joint.h#L39) | 更新六维自由方向           |

### ContactBase

[C++ 声明](../../src/include/assembly/loads/contact_base.h#L81) · [Python 类型](../../python/torchfea/loads/contact_base.pyi#L25) · 继承 [`BaseLoad`](loads.md#baseload)

-   值成员　`m_first` → `Side`、`m_second` → `Side`、`m_self`、`m_initial_detect_ratio`、`m_ignore_min_normal`、`m_ignore_max_normal`
-   [通用方法](README.md#通用方法)　`get_definition`、`get_potential_energy`、`get_force`、`get_force_and_tangent`

| 方法与访问范围                                                                                               | 作用                                 |
| ------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| 受保护 · [`_bind_side(p_side, p_instance, p_surface)`](../../src/include/assembly/loads/contact_base.h#L139) | 连接接触面组和实例的全局坐标偏移     |
| 私有 · [`_evaluate(p_rgc, p_tangent, p_energy)`](../../src/include/assembly/loads/contact_base.h#L149)       | 按调用方需要计算力或同时计算力与切线 |

### ContactBaseDefinition

[C++ 声明](../../src/include/assembly/loads/contact_base.h#L72) · [Python 类型](../../python/torchfea/loads/contact_base.pyi#L23) · 继承 [`LoadDefinition`](loads.md#loaddefinition)

-   值成员　`m_mesh_size`、`m_pair_batch_size`

### ContactBaseParameters

[C++ 声明](../../src/include/assembly/loads/contact_base.h#L12) · [Python 类型](../../python/torchfea/loads/contact_base.pyi#L6) · 继承 [`LoadParameters`](loads.md#loadparameters)

| 方法                                                                                                    | 作用                               |
| ------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| [`validate()`](../../src/include/assembly/loads/contact_base.h#L17)                                     | 校验输入的形状、数据类型或取值范围 |
| [`get_penalty_distance_f()`](../../src/include/assembly/loads/contact_base.h#L20)                       | 读取接触距离参数 f的张量副本       |
| [`set_penalty_distance_f(p_penalty_distance_f)`](../../src/include/assembly/loads/contact_base.h#L23)   | 更新接触距离参数 f                 |
| [`get_penalty_factor_f()`](../../src/include/assembly/loads/contact_base.h#L29)                         | 读取接触惩罚系数 f的张量副本       |
| [`set_penalty_factor_f(p_penalty_factor_f)`](../../src/include/assembly/loads/contact_base.h#L32)       | 更新接触惩罚系数 f                 |
| [`get_penalty_start_g()`](../../src/include/assembly/loads/contact_base.h#L38)                          | 读取接触过渡起点 g的张量副本       |
| [`set_penalty_start_g(p_penalty_start_g)`](../../src/include/assembly/loads/contact_base.h#L41)         | 更新接触过渡起点 g                 |
| [`get_penalty_end_g()`](../../src/include/assembly/loads/contact_base.h#L47)                            | 读取接触过渡终点 g的张量副本       |
| [`set_penalty_end_g(p_penalty_end_g)`](../../src/include/assembly/loads/contact_base.h#L50)             | 更新接触过渡终点 g                 |
| [`get_penalty_threshold_h()`](../../src/include/assembly/loads/contact_base.h#L53)                      | 读取接触阈值 h的张量副本           |
| [`set_penalty_threshold_h(p_penalty_threshold_h)`](../../src/include/assembly/loads/contact_base.h#L56) | 更新接触阈值 h                     |
| [`get_penalty_ratio_h()`](../../src/include/assembly/loads/contact_base.h#L62)                          | 读取接触比例 h的张量副本           |
| [`set_penalty_ratio_h(p_penalty_ratio_h)`](../../src/include/assembly/loads/contact_base.h#L65)         | 更新接触比例 h                     |

### ContactBase::Side

[C++ 声明](../../src/include/assembly/loads/contact_base.h#L89)

-   张量　`m_nodes`
-   值成员　`m_offset`
-   弱引用　`m_surfaces` → `BaseSurface`
-   [通用方法](README.md#通用方法)　`prepare`

### Contact

[C++ 声明](../../src/include/assembly/loads/contact.h#L116) · [Python 类型](../../python/torchfea/loads/contact.pyi#L34) · 继承 [`ContactBase`](loads.md#contactbase)

-   共享持有　`m_definition` → `ContactDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`set_required_DoFs`、`prepare`、`get_definition`

| 方法与访问范围                                                                    | 作用                                       |
| --------------------------------------------------------------------------------- | ------------------------------------------ |
| 私有 · [`bind_parent(p_parent)`](../../src/include/assembly/loads/contact.h#L162) | 保存指向父组件的弱引用，并按需连接下级组件 |

### ContactDefinition

[C++ 声明](../../src/include/assembly/loads/contact.h#L60) · [Python 类型](../../python/torchfea/loads/contact.pyi#L17) · 继承 [`ContactBaseDefinition`](loads.md#contactbasedefinition)

-   构造　[`ContactDefinition(p_instance_name1, p_instance_name2, p_surface_name1, p_surface_name2, p_mesh_size, p_pair_batch_size)`](../../src/include/assembly/loads/contact.h#L83)
-   值成员　`m_instance_name1`、`m_instance_name2`、`m_surface_name1`、`m_surface_name2`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### ContactParameters

[C++ 声明](../../src/include/assembly/loads/contact.h#L12) · [Python 类型](../../python/torchfea/loads/contact.pyi#L6) · 继承 [`ContactBaseParameters`](loads.md#contactbaseparameters)

-   构造　[`ContactParameters(p_penalty_distance_f, p_penalty_factor_f, p_penalty_start_g, p_penalty_end_g, p_penalty_threshold_h, p_penalty_ratio_h)`](../../src/include/assembly/loads/contact.h#L32)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`

### ContactSelf

[C++ 声明](../../src/include/assembly/loads/contact_self.h#L120) · [Python 类型](../../python/torchfea/loads/contact_self.pyi#L36) · 继承 [`ContactBase`](loads.md#contactbase)

-   共享持有　`m_definition` → `ContactSelfDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`interpolate_parameters`、`set_required_DoFs`、`prepare`、`get_definition`

| 方法与访问范围                                                                         | 作用                                       |
| -------------------------------------------------------------------------------------- | ------------------------------------------ |
| 私有 · [`bind_parent(p_parent)`](../../src/include/assembly/loads/contact_self.h#L167) | 保存指向父组件的弱引用，并按需连接下级组件 |

### ContactSelfDefinition

[C++ 声明](../../src/include/assembly/loads/contact_self.h#L60) · [Python 类型](../../python/torchfea/loads/contact_self.pyi#L17) · 继承 [`ContactBaseDefinition`](loads.md#contactbasedefinition)

-   构造　[`ContactSelfDefinition(p_instance_name, p_surface_name, p_ignore_min_normal, p_ignore_max_normal, p_initial_detect_ratio, p_mesh_size, p_pair_batch_size)`](../../src/include/assembly/loads/contact_self.h#L85)
-   值成员　`m_instance_name`、`m_surface_name`、`m_ignore_min_normal`、`m_ignore_max_normal`、`m_initial_detect_ratio`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### ContactSelfParameters

[C++ 声明](../../src/include/assembly/loads/contact_self.h#L12) · [Python 类型](../../python/torchfea/loads/contact_self.pyi#L6) · 继承 [`ContactBaseParameters`](loads.md#contactbaseparameters)

-   构造　[`ContactSelfParameters(p_penalty_distance_f, p_penalty_factor_f, p_penalty_start_g, p_penalty_end_g, p_penalty_threshold_h, p_penalty_ratio_h)`](../../src/include/assembly/loads/contact_self.h#L32)
-   [通用方法](README.md#通用方法)　`detached_copy`、`clone`、`get_type`、`check_values`
