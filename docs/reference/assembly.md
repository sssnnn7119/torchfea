# 装配、实例与约束 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/assembly.md)

装配负责子对象的命名和自由度编号。实例将零件坐标映射到装配，边界与约束确定参与求解的坐标。

| 职责                               | 类型                                                                                                                                                                                                                   |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 装配与全局组装                     | [`Assembly`](assembly.md#assembly) · [`AssemblyDefinition`](assembly.md#assemblydefinition) · [`AssemblyParameters`](assembly.md#assemblyparameters)                                                                   |
| 初始化确定的自由度布局             | [`CoordinateLayout`](assembly.md#coordinatelayout)                                                                                                                                                                     |
| 组装后的残差向量与 COO 切线        | [`System`](assembly.md#system)                                                                                                                                                                                         |
| 零件在全局坐标系中的一次放置       | [`Instance`](assembly.md#instance) · [`InstanceDefinition`](assembly.md#instancedefinition) · [`InstanceParameters`](assembly.md#instanceparameters)                                                                   |
| 具有三个平移和三个旋转分量的参考点 | [`ReferencePoint`](assembly.md#referencepoint) · [`ReferencePointDefinition`](assembly.md#referencepointdefinition) · [`ReferencePointParameters`](assembly.md#referencepointparameters)                               |
| 运动学约束接口                     | [`BaseConstraint`](assembly.md#baseconstraint)                                                                                                                                                                         |
| 运动学约束                         | [`ConstraintDefinition`](assembly.md#constraintdefinition) · [`ConstraintParameters`](assembly.md#constraintparameters)                                                                                                |
| 节点集到参考点的刚性耦合           | [`Couple`](assembly.md#couple) · [`CoupleDefinition`](assembly.md#coupledefinition) · [`CoupleParameters`](assembly.md#coupleparameters)                                                                               |
| 固定分量的边界接口                 | [`BaseBoundary`](assembly.md#baseboundary)                                                                                                                                                                             |
| 边界条件                           | [`BoundaryDefinition`](assembly.md#boundarydefinition) · [`BoundaryParameters`](assembly.md#boundaryparameters)                                                                                                        |
| 实例节点集上的分量约束             | [`BoundaryCondition`](assembly.md#boundarycondition) · [`BoundaryConditionDefinition`](assembly.md#boundaryconditiondefinition) · [`BoundaryConditionParameters`](assembly.md#boundaryconditionparameters)             |
| 参考点上的分量约束                 | [`BoundaryConditionRp`](assembly.md#boundaryconditionrp) · [`BoundaryConditionRpDefinition`](assembly.md#boundaryconditionrpdefinition) · [`BoundaryConditionRpParameters`](assembly.md#boundaryconditionrpparameters) |
| 单位四元数和三维主动旋转           | [`Rotation`](assembly.md#rotation)                                                                                                                                                                                     |

## 类型与成员

### Assembly

[C++ 声明](../../src/include/assembly/assembly.h#L265) · [Python 类型](../../python/torchfea/assembly/assembly.pyi#L80) · 继承 [`Component`](core.md#component)

-   共享持有　`m_definition` → `AssemblyDefinition`、`m_parts` → `Part`、`m_instances` → `Instance`、`m_reference_points` → `ReferencePoint`、`m_loads` → `BaseLoad`、`m_constraints` → `BaseConstraint`、`m_boundaries` → `BaseBoundary`、`m_layout` → `CoordinateLayout`、`m_ordered_constraints` → `BaseConstraint`
-   张量　`m_fixed`、`m_free`、`m_inverse`、`m_rgc`
-   值成员　`m_work_condition` → `WorkCondition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`prepare`

| 方法与访问范围                                                                       | 作用                                                 |
| ------------------------------------------------------------------------------------ | ---------------------------------------------------- |
| [`get_parent()`](../../src/include/assembly/assembly.h#L292)                         | 根装配返回空弱引用                                   |
| [`get_part(p_name)`](../../src/include/assembly/assembly.h#L305)                     | 按名称取得零件                                       |
| [`get_instance(p_name)`](../../src/include/assembly/assembly.h#L318)                 | 按名称取得实例                                       |
| [`get_reference_point(p_name)`](../../src/include/assembly/assembly.h#L331)          | 按名称取得参考点                                     |
| [`get_load(p_name)`](../../src/include/assembly/assembly.h#L347)                     | 按名称取得载荷                                       |
| [`get_constraint(p_name)`](../../src/include/assembly/assembly.h#L360)               | 按名称取得约束                                       |
| [`get_boundary(p_name)`](../../src/include/assembly/assembly.h#L376)                 | 按名称取得边界                                       |
| [`initialize()`](../../src/include/assembly/assembly.h#L379)                         | 分配各成员坐标，排列约束执行顺序，建立边界掩码       |
| [`get_num_rgc_dofs()`](../../src/include/assembly/assembly.h#L382)                   | 返回完整坐标数量                                     |
| [`get_rgc_slice()`](../../src/include/assembly/assembly.h#L385)                      | 读取装配整体的完整坐标区间                           |
| [`get_num_gc_dofs()`](../../src/include/assembly/assembly.h#L391)                    | 返回独立坐标数量                                     |
| [`get_free_rgc_indices()`](../../src/include/assembly/assembly.h#L394)               | 按 GC 顺序读取独立分量在 RGC 中的位置                |
| [`get_rgc_slice(p_name)`](../../src/include/assembly/assembly.h#L398)                | 读取指定实例或参考点的完整坐标区间                   |
| [`get_initial_gc()`](../../src/include/assembly/assembly.h#L401)                     | 创建长度为独立自由度数的双精度零向量                 |
| [`apply(p_start, p_target, p_alpha)`](../../src/include/assembly/assembly.h#L407)    | 在父工况与目标工况之间插值，将参数绑定到各载荷       |
| [`enable_load_gradients(p_names)`](../../src/include/assembly/assembly.h#L415)       | 为选中的工况载荷创建独立的可微叶张量并按名称顺序返回 |
| [`is_prepared()`](../../src/include/assembly/assembly.h#L418)                        | 查询装配的数值准备状态                               |
| [`get_rgc()`](../../src/include/assembly/assembly.h#L424)                            | 复制最近一次求值使用的完整位移缓冲区                 |
| [`gc_to_rgc(p_gc)`](../../src/include/assembly/assembly.h#L434)                      | 展开独立位移，填入边界和从属分量，返回完整向量       |
| [`assemble_rgc_force(p_gc)`](../../src/include/assembly/assembly.h#L440)             | 从 GC 展开位移并组装完整残差，保留约束分量           |
| [`assemble_gc_force(p_gc)`](../../src/include/assembly/assembly.h#L449)              | 按 GC 顺序组装约化残差向量                           |
| [`assemble_rgc_system(p_gc)`](../../src/include/assembly/assembly.h#L459)            | 从 GC 展开位移并组装完整残差和切线                   |
| [`assemble_gc_system(p_gc)`](../../src/include/assembly/assembly.h#L468)             | 同时组装 GC 残差和稀疏切线                           |
| [`total_potential_energy(p_gc)`](../../src/include/assembly/assembly.h#L474)         | 由 GC 计算装配的总势能                               |
| [`get_work_condition()`](../../src/include/assembly/assembly.h#L410)                 | 取得当前工况的独立 CPU 快照                          |
| 私有 · [`_bind_children()`](../../src/include/assembly/assembly.h#L501)              | 创建装配或独立副本时绑定直属组件、实例引用和载荷曲面 |
| 私有 · [`_update_rgc(p_gc)`](../../src/include/assembly/assembly.h#L507)             | 由当前 GC 更新全位移并应用运动学约束                 |
| 私有 · [`_assemble(p_rgc, p_tangent)`](../../src/include/assembly/assembly.h#L514)   | 组装完整坐标残差，按需组装一致切线                   |
| 私有 · [`_assemble_gc(p_gc, p_tangent)`](../../src/include/assembly/assembly.h#L520) | 应用约束和边界，取得约化残差及可选切线               |

### AssemblyDefinition

[C++ 声明](../../src/include/assembly/assembly.h#L53) · [Python 类型](../../python/torchfea/assembly/assembly.pyi#L32) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

-   值成员　`m_parameters` → `AssemblyParameters`
-   共享持有　`m_parts_def` → `PartDefinition`、`m_instances_def` → `InstanceDefinition`、`m_reference_points_def` → `ReferencePointDefinition`、`m_constraints_def` → `ConstraintDefinition`、`m_boundaries_def` → `BoundaryDefinition`、`m_loads_def` → `LoadDefinition`
-   [通用方法](README.md#通用方法)　`create_component`、`serialize`、`deserialize`

| 方法                                                                                      | 作用                                         |
| ----------------------------------------------------------------------------------------- | -------------------------------------------- |
| [`clone()`](../../src/include/assembly/assembly.h#L228)                                   | 递归复制装配及全部子定义，返回独立的只读快照 |
| [`add_part(p_definition, p_name)`](../../src/include/assembly/assembly.h#L65)             | 登记零件，返回分配的名称                     |
| [`set_part_parameters(p_name, p_parameters)`](../../src/include/assembly/assembly.h#L73)  | 替换指定零件的节点参数，保留原有拓扑         |
| [`model_hash(p_data)`](../../src/include/assembly/assembly.h#L77)                         | 由定义的存档字节计算 64 位 FNV-1a 哈希       |
| [`get_model_hash()`](../../src/include/assembly/assembly.h#L80)                           | 返回当前定义的 16 位十六进制模型标识         |
| [`add_instance(p_definition, p_name)`](../../src/include/assembly/assembly.h#L86)         | 登记实例，返回分配的名称                     |
| [`add_reference_point(p_definition, p_name)`](../../src/include/assembly/assembly.h#L95)  | 登记参考点，返回分配的名称                   |
| [`add_load(p_definition, p_name)`](../../src/include/assembly/assembly.h#L104)            | 登记载荷，返回分配的名称                     |
| [`add_constraint(p_definition, p_name)`](../../src/include/assembly/assembly.h#L113)      | 登记约束，返回分配的名称                     |
| [`add_boundary(p_definition, p_name)`](../../src/include/assembly/assembly.h#L122)        | 登记边界，返回分配的名称                     |
| [`get_parts()`](../../src/include/assembly/assembly.h#L128)                               | 读取零件定义表                               |
| [`set_part(p_definition, p_name)`](../../src/include/assembly/assembly.h#L133)            | 按名称写入或替换零件                         |
| [`delete_part(p_name)`](../../src/include/assembly/assembly.h#L141)                       | 按名称移除零件                               |
| [`get_instances()`](../../src/include/assembly/assembly.h#L144)                           | 读取实例定义表                               |
| [`set_instance(p_definition, p_name)`](../../src/include/assembly/assembly.h#L149)        | 按名称写入或替换实例                         |
| [`delete_instance(p_name)`](../../src/include/assembly/assembly.h#L157)                   | 按名称移除实例                               |
| [`get_reference_points()`](../../src/include/assembly/assembly.h#L160)                    | 读取参考点定义表                             |
| [`set_reference_point(p_definition, p_name)`](../../src/include/assembly/assembly.h#L165) | 按名称写入或替换参考点                       |
| [`delete_reference_point(p_name)`](../../src/include/assembly/assembly.h#L174)            | 按名称移除参考点                             |
| [`get_constraints()`](../../src/include/assembly/assembly.h#L180)                         | 读取约束定义表                               |
| [`set_constraint(p_definition, p_name)`](../../src/include/assembly/assembly.h#L185)      | 按名称写入或替换约束                         |
| [`delete_constraint(p_name)`](../../src/include/assembly/assembly.h#L193)                 | 按名称移除约束                               |
| [`get_boundaries()`](../../src/include/assembly/assembly.h#L196)                          | 读取边界定义表                               |
| [`set_boundary(p_definition, p_name)`](../../src/include/assembly/assembly.h#L201)        | 按名称写入或替换边界                         |
| [`delete_boundary(p_name)`](../../src/include/assembly/assembly.h#L209)                   | 按名称移除边界                               |
| [`get_loads()`](../../src/include/assembly/assembly.h#L212)                               | 读取载荷定义表                               |
| [`set_load(p_definition, p_name)`](../../src/include/assembly/assembly.h#L217)            | 按名称写入或替换载荷                         |
| [`delete_load(p_name)`](../../src/include/assembly/assembly.h#L225)                       | 按名称移除载荷                               |

### AssemblyParameters

[C++ 声明](../../src/include/assembly/assembly.h#L37) · [Python 类型](../../python/torchfea/assembly/assembly.pyi#L30) · 继承 [`EmptyParameters`](core.md#emptyparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### CoordinateLayout

[C++ 声明](../../src/include/assembly/assembly.h#L256)

-   值成员　`m_fixed`、`m_free`、`m_inverse`、`m_constraint_order`

### System

[C++ 声明](../../src/include/assembly/assembly.h#L29) · [Python 类型](../../python/torchfea/assembly/assembly.pyi#L18)

-   张量　`m_force`、`m_indices`、`m_values`

### Instance

[C++ 声明](../../src/include/assembly/instance.h#L116) · [Python 类型](../../python/torchfea/assembly/instance.pyi#L29) · 继承 [`AssemblyMember`](core.md#assemblymember)、[`EnergyProvider`](core.md#energyprovider)

-   共享持有　`m_definition` → `InstanceDefinition`、`m_layout` → `CoordinateLayout`
-   弱引用　`m_part` → `Part`
-   张量　`m_rotation_matrix`、`m_translation`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`set_required_DoFs`、`get_definition`、`get_parameters`、`get_potential_energy`、`get_force`、`get_force_and_tangent`

| 方法与访问范围                                                                     | 作用                                            |
| ---------------------------------------------------------------------------------- | ----------------------------------------------- |
| [`get_nodes(p_indices)`](../../src/include/assembly/instance.h#L134)               | 读取放置后全部或指定行的节点坐标                |
| [`get_node_rgc_indices(p_indices)`](../../src/include/assembly/instance.h#L139)    | 读取所选节点的全局平移分量索引                  |
| [`get_local_displacement(p_rgc)`](../../src/include/assembly/instance.h#L145)      | 从整套 RGC 取出实例位移，旋回零件局部坐标系     |
| [`set_surface_dofs(p_name, p_mask)`](../../src/include/assembly/instance.h#L151)   | 将指定面涉及的节点分量写入自由度掩码            |
| [`get_part()`](../../src/include/assembly/instance.h#L172)                         | 借用该实例关联的零件                            |
| [`get_element_rgc_indices(p_name)`](../../src/include/assembly/instance.h#L176)    | 返回指定单元块在该实例中的完整坐标索引          |
| [`get_element_gc_indices(p_name)`](../../src/include/assembly/instance.h#L180)     | 返回指定单元块的约化坐标索引，已消去分量标为 −1 |
| [`get_shared_part()`](../../src/include/assembly/instance.h#L186)                  | 锁定弱引用，在调用期间保持零件存活              |
| [`get_rotation_matrix()`](../../src/include/assembly/instance.h#L191)              | 返回实例放置的旋转矩阵                          |
| [`get_translation()`](../../src/include/assembly/instance.h#L196)                  | 读取实例放置的平移向量                          |
| 私有 · [`_get_required_rgc_dofs()`](../../src/include/assembly/instance.h#L241)    | 提供本组件所占的完整坐标数                      |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/assembly/instance.h#L248) | 将局部贡献旋转到装配坐标系并平移编号            |

### InstanceDefinition

[C++ 声明](../../src/include/assembly/instance.h#L71) · [Python 类型](../../python/torchfea/assembly/instance.pyi#L22) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

-   构造　[`InstanceDefinition(p_part, p_parameters)`](../../src/include/assembly/instance.h#L84)
-   值成员　`m_part_name`、`m_parameters` → `InstanceParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`serialize`、`deserialize`

### InstanceParameters

[C++ 声明](../../src/include/assembly/instance.h#L18) · [Python 类型](../../python/torchfea/assembly/instance.pyi#L15) · 继承 [`ComponentParameters`](core.md#componentparameters)

-   构造　[`InstanceParameters(p_translation, p_rotation)`](../../src/include/assembly/instance.h#L29)
-   张量　`m_translation`、`m_rotation`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### ReferencePoint

[C++ 声明](../../src/include/assembly/reference_point.h#L100) · [Python 类型](../../python/torchfea/assembly/reference_point.pyi#L20) · 继承 [`AssemblyMember`](core.md#assemblymember)

-   张量　`m_node`
-   共享持有　`m_definition` → `ReferencePointDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_parameters`

| 方法与访问范围                                                                         | 作用                         |
| -------------------------------------------------------------------------------------- | ---------------------------- |
| [`get_node()`](../../src/include/assembly/reference_point.h#L120)                      | 读取参考点初始位置 [3]       |
| [`get_translation_indices()`](../../src/include/assembly/reference_point.h#L123)       | 读取参考点三个平移分量的索引 |
| 私有 · [`_get_required_rgc_dofs()`](../../src/include/assembly/reference_point.h#L152) | 提供本组件所占的完整坐标数   |

### ReferencePointDefinition

[C++ 声明](../../src/include/assembly/reference_point.h#L58) · [Python 类型](../../python/torchfea/assembly/reference_point.pyi#L16) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

-   构造　[`ReferencePointDefinition(p_parameters)`](../../src/include/assembly/reference_point.h#L69)
-   值成员　`m_parameters` → `ReferencePointParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`serialize`、`deserialize`

### ReferencePointParameters

[C++ 声明](../../src/include/assembly/reference_point.h#L10) · [Python 类型](../../python/torchfea/assembly/reference_point.pyi#L12) · 继承 [`ComponentParameters`](core.md#componentparameters)

-   构造　[`ReferencePointParameters(p_node)`](../../src/include/assembly/reference_point.h#L19)
-   张量　`m_node`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### BaseConstraint

[C++ 声明](../../src/include/assembly/constraints/base.h#L62) · [Python 类型](../../python/torchfea/constraints/base.pyi#L8) · 继承 [`AssemblyMember`](core.md#assemblymember)

-   张量　`m_input_indices`、`m_output_indices`
-   值成员　`m_output_dofs`、`m_input_dofs`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`set_required_DoFs`、`get_definition`

| 方法与访问范围                                                                                         | 作用                                       |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------ |
| [`modify_RGC(p_rgc)`](../../src/include/assembly/constraints/base.h#L78)                               | 用驱动坐标计算被耦合节点的位移             |
| [`modify_R_K(p_rgc, p_force, p_indices, p_values)`](../../src/include/assembly/constraints/base.h#L86) | 将从属分量的残差和切线传回驱动坐标         |
| [`get_output_dofs()`](../../src/include/assembly/constraints/base.h#L90)                               | 读取边界固定或约束决定的全局分量           |
| [`get_input_dofs()`](../../src/include/assembly/constraints/base.h#L93)                                | 读取约束使用的驱动坐标索引                 |
| 受保护 · [`build_dofs()`](../../src/include/assembly/constraints/base.h#L133)                          | 根据已分配的坐标范围建立输入或输出自由度表 |

### ConstraintDefinition

[C++ 声明](../../src/include/assembly/constraints/base.h#L22) · [Python 类型](../../python/torchfea/constraints/base.pyi#L6) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`deserialize`、`register_type`、`_registry`

### ConstraintParameters

[C++ 声明](../../src/include/assembly/constraints/base.h#L16) · [Python 类型](../../python/torchfea/constraints/base.pyi#L5) · 继承 [`EmptyParameters`](core.md#emptyparameters)

约束参数的公共基类。

### Couple

[C++ 声明](../../src/include/assembly/constraints/couple.h#L76) · [Python 类型](../../python/torchfea/constraints/couple.pyi#L15) · 继承 [`BaseConstraint`](assembly.md#baseconstraint)

-   张量　`m_offsets`
-   共享持有　`m_definition` → `CoupleDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_parameters`

| 方法与访问范围                                                                                            | 作用                                       |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`get_offsets()`](../../src/include/assembly/constraints/couple.h#L90)                                    | 取得耦合节点相对参考点的初始偏移           |
| [`modify_RGC(p_rgc)`](../../src/include/assembly/constraints/couple.h#L98)                                | 用驱动坐标计算被耦合节点的位移             |
| [`modify_R_K(p_rgc, p_force, p_indices, p_values)`](../../src/include/assembly/constraints/couple.h#L106) | 将从属分量的残差和切线传回驱动坐标         |
| 私有 · [`_compute_offsets()`](../../src/include/assembly/constraints/couple.h#L130)                       | 计算耦合节点相对参考点的初始偏移           |
| 私有 · [`build_dofs()`](../../src/include/assembly/constraints/couple.h#L133)                             | 根据已分配的坐标范围建立输入或输出自由度表 |

### CoupleDefinition

[C++ 声明](../../src/include/assembly/constraints/couple.h#L30) · [Python 类型](../../python/torchfea/constraints/couple.pyi#L7) · 继承 [`ConstraintDefinition`](assembly.md#constraintdefinition)

-   构造　[`CoupleDefinition(p_instance_name, p_node_set_name, p_rp_name)`](../../src/include/assembly/constraints/couple.h#L49)
-   值成员　`m_instance_name`、`m_node_set_name`、`m_rp_name`、`m_parameters` → `CoupleParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### CoupleParameters

[C++ 声明](../../src/include/assembly/constraints/couple.h#L14) · [Python 类型](../../python/torchfea/constraints/couple.pyi#L5) · 继承 [`ConstraintParameters`](assembly.md#constraintparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### BaseBoundary

[C++ 声明](../../src/include/assembly/boundarys/base.h#L62) · [Python 类型](../../python/torchfea/boundarys/base.pyi#L8) · 继承 [`AssemblyMember`](core.md#assemblymember)

-   值成员　`m_output_dofs`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_required_DoFs`、`get_definition`

| 方法与访问范围                                                              | 作用                                       |
| --------------------------------------------------------------------------- | ------------------------------------------ |
| [`get_output_dofs()`](../../src/include/assembly/boundarys/base.h#L75)      | 读取边界固定或约束决定的全局分量           |
| 受保护 · [`build_dofs()`](../../src/include/assembly/boundarys/base.h#L100) | 根据已分配的坐标范围建立输入或输出自由度表 |

### BoundaryDefinition

[C++ 声明](../../src/include/assembly/boundarys/base.h#L22) · [Python 类型](../../python/torchfea/boundarys/base.pyi#L6) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`deserialize`、`register_type`、`_registry`

### BoundaryParameters

[C++ 声明](../../src/include/assembly/boundarys/base.h#L16) · [Python 类型](../../python/torchfea/boundarys/base.pyi#L5) · 继承 [`EmptyParameters`](core.md#emptyparameters)

边界参数的公共基类。

### BoundaryCondition

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition.h#L80) · [Python 类型](../../python/torchfea/boundarys/boundary_condition.pyi#L19) · 继承 [`BaseBoundary`](assembly.md#baseboundary)

-   共享持有　`m_definition` → `BoundaryConditionDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`

| 方法与访问范围                                                                          | 作用                                       |
| --------------------------------------------------------------------------------------- | ------------------------------------------ |
| 私有 · [`build_dofs()`](../../src/include/assembly/boundarys/boundary_condition.h#L114) | 根据已分配的坐标范围建立输入或输出自由度表 |

### BoundaryConditionDefinition

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition.h#L32) · [Python 类型](../../python/torchfea/boundarys/boundary_condition.pyi#L8) · 继承 [`BoundaryDefinition`](assembly.md#boundarydefinition)

-   构造　[`BoundaryConditionDefinition(p_instance_name, p_node_set_name, p_components)`](../../src/include/assembly/boundarys/boundary_condition.h#L52)
-   值成员　`m_instance_name`、`m_node_set_name`、`m_components`、`m_parameters` → `BoundaryConditionParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### BoundaryConditionParameters

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition.h#L16) · [Python 类型](../../python/torchfea/boundarys/boundary_condition.pyi#L6) · 继承 [`BoundaryParameters`](assembly.md#boundaryparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### BoundaryConditionRp

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition_rp.h#L76) · [Python 类型](../../python/torchfea/boundarys/boundary_condition_rp.pyi#L15) · 继承 [`BaseBoundary`](assembly.md#baseboundary)

-   共享持有　`m_definition` → `BoundaryConditionRpDefinition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`

| 方法与访问范围                                                                             | 作用                                       |
| ------------------------------------------------------------------------------------------ | ------------------------------------------ |
| 私有 · [`build_dofs()`](../../src/include/assembly/boundarys/boundary_condition_rp.h#L110) | 根据已分配的坐标范围建立输入或输出自由度表 |

### BoundaryConditionRpDefinition

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition_rp.h#L32) · [Python 类型](../../python/torchfea/boundarys/boundary_condition_rp.pyi#L8) · 继承 [`BoundaryDefinition`](assembly.md#boundarydefinition)

-   构造　[`BoundaryConditionRpDefinition(p_rp_name, p_components)`](../../src/include/assembly/boundarys/boundary_condition_rp.h#L50)
-   值成员　`m_rp_name`、`m_components`、`m_parameters` → `BoundaryConditionRpParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`write_fields`、`read_fields`、`get_type`

### BoundaryConditionRpParameters

[C++ 声明](../../src/include/assembly/boundarys/boundary_condition_rp.h#L16) · [Python 类型](../../python/torchfea/boundarys/boundary_condition_rp.pyi#L6) · 继承 [`BoundaryParameters`](assembly.md#boundaryparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### Rotation

[C++ 声明](../../src/include/utils/rotation.h#L32)

-   构造　[`Rotation(p_quaternion)`](../../src/include/utils/rotation.h#L38)
-   张量　`m_quaternion`

| 方法                                                                              | 作用                                       |
| --------------------------------------------------------------------------------- | ------------------------------------------ |
| [`from_quaternion(p_quaternion)`](../../src/include/utils/rotation.h#L44)         | 由标量在前的四元数构造归一化旋转           |
| [`from_rotvec(p_rotation_vector)`](../../src/include/utils/rotation.h#L50)        | 由旋转轴乘弧度构造旋转                     |
| [`from_matrix(p_matrix)`](../../src/include/utils/rotation.h#L56)                 | 由正交旋转矩阵构造旋转                     |
| [`from_euler(p_angles, p_degrees)`](../../src/include/utils/rotation.h#L63)       | 由 XYZ 欧拉角构造旋转，默认单位为弧度      |
| [`as_quaternion()`](../../src/include/utils/rotation.h#L68)                       | 返回单位四元数 [w,x,y,z] 的副本            |
| [`as_matrix()`](../../src/include/utils/rotation.h#L73)                           | 返回 3×3 主动旋转矩阵                      |
| [`as_rotvec()`](../../src/include/utils/rotation.h#L78)                           | 返回主值旋转向量，模长为弧度               |
| [`as_euler(p_degrees)`](../../src/include/utils/rotation.h#L84)                   | 读取 XYZ 欧拉角，可选角度制                |
| [`matrix_derivatives(p_rotation_vector)`](../../src/include/utils/rotation.h#L91) | 返回旋转矩阵及其对旋转向量的一阶和二阶导数 |
| [`inverse()`](../../src/include/utils/rotation.h#L97)                             | 返回逆旋转                                 |
| [`compose(p_other)`](../../src/include/utils/rotation.h#L103)                     | 合成旋转，先作用传入的旋转，再作用当前旋转 |
| [`apply(p_vector)`](../../src/include/utils/rotation.h#L109)                      | 对末维为 3 的向量执行主动旋转              |
