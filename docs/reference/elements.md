# 单元与积分数据 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/part.md)

`BaseElement` 声明通用接口，`Element3D` 实现三维实体计算，具体型号提供形函数、积分规则和局部面编号。

| 职责                             | 类型                                                                                                                                                       |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 单元块                           | [`ElementDefinition`](elements.md#elementdefinition) · [`ElementParameters`](elements.md#elementparameters)                                                |
| 通用单元接口                     | [`BaseElement`](elements.md#baseelement)                                                                                                                   |
| 按单元、节点和方向展开的局部编号 | [`ElementDofs`](elements.md#elementdofs)                                                                                                                   |
| 三维实体的几何映射与积分         | [`Element3D`](elements.md#element3d) · [`Element3DDefinition`](elements.md#element3ddefinition) · [`Element3DParameters`](elements.md#element3dparameters) |
| 实体形函数、导数与自然积分权重   | [`SolidQuadrature`](elements.md#solidquadrature)                                                                                                           |
| 四节点四面体                     | [`C3D4`](elements.md#c3d4) · [`C3D4Definition`](elements.md#c3d4definition) · [`C3D4Parameters`](elements.md#c3d4parameters)                               |
| 六节点楔形体                     | [`C3D6`](elements.md#c3d6) · [`C3D6Definition`](elements.md#c3d6definition) · [`C3D6Parameters`](elements.md#c3d6parameters)                               |
| 八节点六面体                     | [`C3D8`](elements.md#c3d8) · [`C3D8Definition`](elements.md#c3d8definition) · [`C3D8Parameters`](elements.md#c3d8parameters)                               |
| 十节点四面体                     | [`C3D10`](elements.md#c3d10) · [`C3D10Definition`](elements.md#c3d10definition) · [`C3D10Parameters`](elements.md#c3d10parameters)                         |
| 十五节点楔形体                   | [`C3D15`](elements.md#c3d15) · [`C3D15Definition`](elements.md#c3d15definition) · [`C3D15Parameters`](elements.md#c3d15parameters)                         |
| 二十节点六面体                   | [`C3D20`](elements.md#c3d20) · [`C3D20Definition`](elements.md#c3d20definition) · [`C3D20Parameters`](elements.md#c3d20parameters)                         |

`C3D4Definition` 等六种实体定义沿用 `ElementDefinition(p_elems, p_material)` 构造函数。`p_elems` 为零基连接表，`p_material` 为可选材料定义。下表中 `e` 表示单元数，`q` 表示积分点数，`a` 表示每单元节点数。

## 类型与成员

### ElementDefinition

[C++ 声明](../../src/include/part/elements/base.h#L27) · [Python 类型](../../python/torchfea/elements/base.pyi#L15) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   构造　[`ElementDefinition(p_elems, p_material)`](../../src/include/part/elements/base.h#L43)
-   值成员　`m_elems`、`m_material_element_indices`
-   共享持有　`m_materials_def` → `MaterialDefinition`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`deserialize`、`register_type`、`_registry`

| 方法                                                                                                  | 作用                                                                                   |
| ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| [`get_materials()`](../../src/include/part/elements/base.h#L35)                                       | 读取材料定义表                                                                         |
| [`get_material_element_indices()`](../../src/include/part/elements/base.h#L38)                        | 读取各材料选中的单元行                                                                 |
| [`add_material(p_definition, p_name, p_element_indices)`](../../src/include/part/elements/base.h#L73) | 登记材料及其可选单元行选择，重叠区域的响应叠加                                         |
| [`create_quadratic()`](../../src/include/part/elements/base.h#L87)                                    | 可升阶的一次单元返回空的二次块定义，沿用材料和附加能量。其他单元返回空指针             |
| [`get_midside_nodes()`](../../src/include/part/elements/base.h#L84)                                   | 返回 `MidsideNodes`，其中 `m_corners` 是角点数，`m_edges` 按中间节点顺序给出局部端点对 |

### ElementParameters

[C++ 声明](../../src/include/part/elements/base.h#L21) · [Python 类型](../../python/torchfea/elements/base.pyi#L13) · 继承 [`EmptyParameters`](core.md#emptyparameters)

单元块参数基类。

### BaseElement

[C++ 声明](../../src/include/part/elements/base.h#L144) · [Python 类型](../../python/torchfea/elements/base.pyi#L41) · 继承 [`Component`](core.md#component)、[`EnergyProvider`](core.md#energyprovider)

-   共享持有　`m_local_rgc_indices` → `ElementDofs`
-   弱引用　`m_parent` → `Part`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_parent`、`get_definition`、`get_surface_nodes`

| 方法与访问范围                                                                  | 作用                                           |
| ------------------------------------------------------------------------------- | ---------------------------------------------- |
| [`index_tensor(p_dofs)`](../../src/include/part/elements/base.h#L159)           | 将编号记录转为按单元、节点和分量排列的整数张量 |
| [`get_num_elements()`](../../src/include/part/elements/base.h#L167)             | 返回单元块行数                                 |
| [`get_num_nodes_per_element()`](../../src/include/part/elements/base.h#L172)    | 返回每个单元的插值节点数                       |
| [`get_local_rgc_indices()`](../../src/include/part/elements/base.h#L193)        | 取得零件内按单元连接顺序排列的自由度编号       |
| 受保护 · [`bind_parent(p_parent)`](../../src/include/part/elements/base.h#L201) | 保存指向父组件的弱引用，并按需连接下级组件     |

### ElementDofs

[C++ 声明](../../src/include/part/elements/base.h#L137)

-   值成员　`m_indices`、`m_shape`

### Element3D

[C++ 声明](../../src/include/part/elements/dimension3/element_3d.h#L105) · [Python 类型](../../python/torchfea/elements/dimension3/element_3d.pyi#L17) · 继承 [`BaseElement`](elements.md#baseelement)

-   张量　`m_material_element_indices`、`m_jacobian`、`m_force_indices`、`m_tangent_indices`、`m_index_matrix_coalesce`、`m_gradients`、`m_weights`、`m_shape`
-   常量　`m_powers`
-   共享持有　`m_energies` → `ElementEnergy`、`m_materials` → `MaterialsBase`
-   [通用方法](README.md#通用方法)　`set_required_DoFs`、`get_definition`、`quadrature`、`get_potential_energy`、`get_force`、`get_force_and_tangent`、`prepare`

| 方法与访问范围                                                                                                                     | 作用                                                       |
| ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| [`get_material(p_name)`](../../src/include/part/elements/dimension3/element_3d.h#L135)                                             | 按名称访问材料本体。仅有一个材料时可省略名称               |
| [`get_energy(p_name)`](../../src/include/part/elements/dimension3/element_3d.h#L144)                                               | 取得指定附加能量定义                                       |
| [`get_num_elements()`](../../src/include/part/elements/dimension3/element_3d.h#L158)                                               | 返回单元块行数                                             |
| [`get_num_nodes_per_element()`](../../src/include/part/elements/dimension3/element_3d.h#L163)                                      | 返回每个单元的插值节点数                                   |
| [`get_jacobian()`](../../src/include/part/elements/dimension3/element_3d.h#L168)                                                   | 读取参考等参映射的 Jacobian [e,q,3,3]                      |
| [`get_gradients()`](../../src/include/part/elements/dimension3/element_3d.h#L173)                                                  | 读取参考坐标下的形函数梯度 [e,q,a,3]                       |
| [`get_shape_hessians()`](../../src/include/part/elements/dimension3/element_3d.h#L177)                                             | 返回参考坐标下形函数的二阶导数 [e,q,a,3,3]                 |
| [`get_nodal_volumes()`](../../src/include/part/elements/dimension3/element_3d.h#L181)                                              | 将参考体积分配给节点并合并共享节点，返回节点索引和体积权重 |
| [`get_weights()`](../../src/include/part/elements/dimension3/element_3d.h#L186)                                                    | 读取参考体积积分权重 [e,q]                                 |
| [`get_gaussian_points()`](../../src/include/part/elements/dimension3/element_3d.h#L189)                                            | 取得零件参考系的积分点坐标 [e,q,3]                         |
| [`get_shape_functions()`](../../src/include/part/elements/dimension3/element_3d.h#L192)                                            | 读取形函数值 [q,a]                                         |
| [`get_deformation_gradient(p_displacement)`](../../src/include/part/elements/dimension3/element_3d.h#L196)                         | 根据零件局部位移计算各积分点的变形梯度                     |
| [`get_strain_energy_density(p_displacement)`](../../src/include/part/elements/dimension3/element_3d.h#L203)                        | 从局部位移求各积分点的材料应变能密度                       |
| [`get_first_piola_stress(p_displacement)`](../../src/include/part/elements/dimension3/element_3d.h#L210)                           | 由局部位移计算第一类 Piola 应力                            |
| [`get_first_piola_stress_from_gradient(p_F)`](../../src/include/part/elements/dimension3/element_3d.h#L215)                        | 使用给定的变形梯度计算第一类 Piola 应力                    |
| 受保护 · [`shallow_copy(p_copy, p_device)`](../../src/include/part/elements/dimension3/element_3d.h#L257)                          | 向派生类新建的副本写入设备与基类共享数据                   |
| 受保护 · [`make_shape(p_coefficients, p_points)`](../../src/include/part/elements/dimension3/element_3d.h#L268)                    | 在固定自然积分点计算形函数值与自然导数                     |
| 受保护 · [`make_shape_hessians(p_coefficients, p_points)`](../../src/include/part/elements/dimension3/element_3d.h#L331)           | 在自然积分点计算形函数二阶导数                             |
| 受保护 · [`make_rule(p_shape, p_hessians, p_node_count, p_weights)`](../../src/include/part/elements/dimension3/element_3d.h#L380) | 将预计算形函数和权重组织成积分规则                         |
| 私有 · [`bind_parent(p_parent)`](../../src/include/part/elements/dimension3/element_3d.h#L398)                                     | 保存指向父组件的弱引用，并按需连接下级组件                 |
| 私有 · [`_local_displacement(p_displacement)`](../../src/include/part/elements/dimension3/element_3d.h#L402)                       | 将零件节点位移按单元连接关系收集                           |
| 私有 · [`_material_energy_density(p_u)`](../../src/include/part/elements/dimension3/element_3d.h#L406)                             | 汇总各材料分区的应变能密度                                 |
| 私有 · [`_deformation_gradient(p_u)`](../../src/include/part/elements/dimension3/element_3d.h#L410)                                | 由单元局部位移和参考梯度构造变形梯度                       |
| 私有 · [`_constitutive(p_F, p_tangent)`](../../src/include/part/elements/dimension3/element_3d.h#L416)                             | 计算各材料分区的应力和可选切线                             |
| 私有 · [`_evaluate(p_rgc, p_tangent)`](../../src/include/part/elements/dimension3/element_3d.h#L423)                               | 按调用方需要计算力或同时计算力与切线                       |

### Element3DDefinition

[C++ 声明](../../src/include/part/elements/dimension3/element_3d.h#L32) · [Python 类型](../../python/torchfea/elements/dimension3/element_3d.pyi#L9) · 继承 [`ElementDefinition`](elements.md#elementdefinition)

-   共享持有　`m_energies_def` → `ElementEnergyDefinition`
-   [通用方法](README.md#通用方法)　`write_fields`、`read_fields`

| 方法                                                                                                    | 作用                                         |
| ------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| [`add_energy(p_definition, p_name)`](../../src/include/part/elements/dimension3/element_3d.h#L52)       | 为实体块登记附加单元能量项                   |
| [`delete_energy(p_name)`](../../src/include/part/elements/dimension3/element_3d.h#L62)                  | 按名称移除附加能量定义                       |
| [`get_energy(p_name)`](../../src/include/part/elements/dimension3/element_3d.h#L66)                     | 取得指定附加能量定义                         |
| [`get_energies()`](../../src/include/part/elements/dimension3/element_3d.h#L72)                         | 读取按名称登记的附加能量定义                 |
| 受保护 · [`_clone_contributions()`](../../src/include/part/elements/dimension3/element_3d.h#L85)        | 深复制材料和附加能量的定义与参数             |
| 受保护 · [`_copy_contributions(p_target)`](../../src/include/part/elements/dimension3/element_3d.h#L93) | 将同一快照内的材料分区与附加能量指派给升阶块 |

### Element3DParameters

[C++ 声明](../../src/include/part/elements/dimension3/element_3d.h#L26) · [Python 类型](../../python/torchfea/elements/dimension3/element_3d.pyi#L7) · 继承 [`ElementParameters`](elements.md#elementparameters)

三维实体单元参数基类。

### SolidQuadrature

[C++ 声明](../../src/include/part/elements/dimension3/element_3d.h#L17)

-   张量　`m_derivatives`、`m_weights`、`m_shape`、`m_natural_hessians`

### C3D4

[C++ 声明](../../src/include/part/elements/dimension3/c3d4.h#L61) · [Python 类型](../../python/torchfea/elements/dimension3/c3d4.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D4Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D4Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d4.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d4.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D4Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`create_quadratic()`](../../src/include/part/elements/dimension3/c3d4.h#L45) 按块创建对应二次单元的定义。

### C3D4Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d4.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d4.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### C3D6

[C++ 声明](../../src/include/part/elements/dimension3/c3d6.h#L61) · [Python 类型](../../python/torchfea/elements/dimension3/c3d6.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D6Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D6Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d6.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d6.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D6Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`create_quadratic()`](../../src/include/part/elements/dimension3/c3d6.h#L45) 按块创建对应二次单元的定义。

### C3D6Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d6.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d6.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### C3D8

[C++ 声明](../../src/include/part/elements/dimension3/c3d8.h#L61) · [Python 类型](../../python/torchfea/elements/dimension3/c3d8.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D8Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D8Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d8.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d8.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D8Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`create_quadratic()`](../../src/include/part/elements/dimension3/c3d8.h#L45) 按块创建对应二次单元的定义。

### C3D8Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d8.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d8.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### C3D10

[C++ 声明](../../src/include/part/elements/dimension3/c3d10.h#L65) · [Python 类型](../../python/torchfea/elements/dimension3/c3d10.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D10Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D10Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d10.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d10.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D10Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`get_midside_nodes()`](../../src/include/part/elements/dimension3/c3d10.h#L45) 给出该二次单元中间节点的局部边序。

### C3D10Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d10.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d10.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### C3D15

[C++ 声明](../../src/include/part/elements/dimension3/c3d15.h#L66) · [Python 类型](../../python/torchfea/elements/dimension3/c3d15.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D15Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D15Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d15.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d15.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D15Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`get_midside_nodes()`](../../src/include/part/elements/dimension3/c3d15.h#L45) 给出该二次单元中间节点的局部边序。

### C3D15Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d15.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d15.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### C3D20

[C++ 声明](../../src/include/part/elements/dimension3/c3d20.h#L66) · [Python 类型](../../python/torchfea/elements/dimension3/c3d20.pyi#L8) · 继承 [`Element3D`](elements.md#element3d)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`、`m_num_surfaces`、`m_surface_nodes`
-   共享持有　`m_definition` → `C3D20Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`get_surface_nodes`、`quadrature`

### C3D20Definition

[C++ 声明](../../src/include/part/elements/dimension3/c3d20.h#L31) · [Python 类型](../../python/torchfea/elements/dimension3/c3d20.pyi#L6) · 继承 [`Element3DDefinition`](elements.md#element3ddefinition)

-   值成员　`m_parameters` → `C3D20Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`clone`、`_create_component`、`get_type`

[`get_midside_nodes()`](../../src/include/part/elements/dimension3/c3d20.h#L45) 给出该二次单元中间节点的局部边序。

### C3D20Parameters

[C++ 声明](../../src/include/part/elements/dimension3/c3d20.h#L15) · [Python 类型](../../python/torchfea/elements/dimension3/c3d20.pyi#L5) · 继承 [`Element3DParameters`](elements.md#element3dparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`
