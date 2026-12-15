# 零件、选面与插值 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/part.md)

零件把节点、单元块与选区放在同一个局部编号下。具名曲面管理按插值类型分组的面。

| 职责                       | 类型                                                                                                                                                                                                                            |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 零件网格、单元块和选区     | [`Part`](part.md#part) · [`PartDefinition`](part.md#partdefinition) · [`PartParameters`](part.md#partparameters)                                                                                                                |
| 一组单元行和一个局部面号   | [`SurfaceGroup`](part.md#surfacegroup)                                                                                                                                                                                          |
| 按名称选取的完整曲面       | [`Surface`](part.md#surface) · [`SurfaceDefinition`](part.md#surfacedefinition) · [`SurfaceParameters`](part.md#surfaceparameters)                                                                                              |
| 同类面的插值与积分         | [`BaseSurface`](part.md#basesurface) · [`BaseSurfaceDefinition::Type`](part.md#basesurfacedefinitiontype) · [`BaseSurfaceDefinition`](part.md#basesurfacedefinition) · [`BaseSurfaceParameters`](part.md#basesurfaceparameters) |
| 自然坐标下的面形函数及权重 | [`SurfaceQuadrature`](part.md#surfacequadrature)                                                                                                                                                                                |
| 三节点三角形面             | [`T3`](part.md#t3) · [`T3Definition`](part.md#t3definition) · [`T3Parameters`](part.md#t3parameters)                                                                                                                            |
| 六节点三角形面             | [`T6`](part.md#t6) · [`T6Definition`](part.md#t6definition) · [`T6Parameters`](part.md#t6parameters)                                                                                                                            |
| 四节点四边形面             | [`Q4`](part.md#q4) · [`Q4Definition`](part.md#q4definition) · [`Q4Parameters`](part.md#q4parameters)                                                                                                                            |
| 八节点四边形面             | [`Q8`](part.md#q8) · [`Q8Definition`](part.md#q8definition) · [`Q8Parameters`](part.md#q8parameters)                                                                                                                            |

`T3Definition`、`T6Definition`、`Q4Definition` 和 `Q8Definition` 沿用 `BaseSurfaceDefinition(p_elems)` 构造函数。每行保存一个面的局部节点索引。

## 类型与成员

### Part

[C++ 声明](../../src/include/part/part.h#L197) · [Python 类型](../../python/torchfea/part.pyi#L51) · 继承 [`Component`](core.md#component)

-   张量　`m_nodes`
-   常量　`m_exterior_name`
-   共享持有　`m_definition` → `PartDefinition`、`m_parameters` → `PartParameters`、`m_midpoint_edges`、`m_node_sets`、`m_elements` → `BaseElement`、`m_surfaces` → `Surface`
-   弱引用　`m_parent` → `Assembly`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`set_required_DoFs`、`get_definition`、`get_parameters`、`set_parameters`、`get_parent`

| 方法与访问范围                                                                         | 作用                                         |
| -------------------------------------------------------------------------------------- | -------------------------------------------- |
| [`get_surfaces(p_name)`](../../src/include/part/part.h#L215)                           | 读取当前关联的面插值组                       |
| [`get_node_count()`](../../src/include/part/part.h#L221)                               | 返回当前零件的节点数，包含升阶生成的节点     |
| [`get_node_set(p_name)`](../../src/include/part/part.h#L228)                           | 读取选定节点集的局部行号，包含升阶加入的节点 |
| [`set_node_dofs(p_rows, p_mask)`](../../src/include/part/part.h#L241)                  | 标记给定节点的平移分量                       |
| [`set_surface_dofs(p_name, p_mask)`](../../src/include/part/part.h#L247)               | 将指定面涉及的节点分量写入自由度掩码         |
| [`get_reference_nodes()`](../../src/include/part/part.h#L268)                          | 返回含升阶节点的参考坐标，保留坐标计算图     |
| [`get_node_sets()`](../../src/include/part/part.h#L271)                                | 读取当前网格上的具名节点集                   |
| [`get_element(p_name)`](../../src/include/part/part.h#L291)                            | 按名称取得单元块                             |
| [`get_surface(p_name)`](../../src/include/part/part.h#L302)                            | 按名称取得曲面                               |
| [`get_nodes()`](../../src/include/part/part.h#L312)                                    | 读取零件参数中的原始节点坐标副本             |
| [`get_surface_connectivity(p_name)`](../../src/include/part/part.h#L317)               | 将选面条目展开为零件局部的面节点行           |
| 私有 · [`_convert_linear_to_quadratic_elements()`](../../src/include/part/part.h#L343) | 生成共用边的中间节点编号并更新二次单元连接表 |
| 私有 · [`_bind_children()`](../../src/include/part/part.h#L346)                        | 绑定单元和曲面的父零件                       |
| 私有 · [`bind_parent(p_parent)`](../../src/include/part/part.h#L349)                   | 保存指向父组件的弱引用，并按需连接下级组件   |

### PartDefinition

[C++ 声明](../../src/include/part/part.h#L67) · [Python 类型](../../python/torchfea/part.pyi#L19) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

-   构造　[`PartDefinition(p_parameters, p_order)`](../../src/include/part/part.h#L80)
-   值成员　`m_parameters` → `PartParameters`、`m_order`、`m_node_sets`
-   共享持有　`m_elements_def` → `ElementDefinition`、`m_surfaces_def` → `SurfaceDefinition`
-   [通用方法](README.md#通用方法)　`create_component`、`serialize`、`deserialize`

| 方法                                                                      | 作用                                                 |
| ------------------------------------------------------------------------- | ---------------------------------------------------- |
| [`get_node_sets()`](../../src/include/part/part.h#L86)                    | 读取原始网格的节点集                                 |
| [`add_node_set(p_rows, p_name)`](../../src/include/part/part.h#L92)       | 登记节点集，返回分配的名称                           |
| [`set_node_set(p_rows, p_name)`](../../src/include/part/part.h#L109)      | 按名称写入或替换节点集                               |
| [`delete_node_set(p_name)`](../../src/include/part/part.h#L117)           | 按名称移除节点集                                     |
| [`add_element(p_definition, p_name)`](../../src/include/part/part.h#L123) | 登记单元块，返回分配的名称                           |
| [`add_surface(p_definition, p_name)`](../../src/include/part/part.h#L132) | 登记曲面，返回分配的名称                             |
| [`get_elements()`](../../src/include/part/part.h#L138)                    | 读取单元块定义表                                     |
| [`set_element(p_definition, p_name)`](../../src/include/part/part.h#L143) | 按名称写入或替换单元块                               |
| [`delete_element(p_name)`](../../src/include/part/part.h#L151)            | 按名称移除单元块                                     |
| [`get_surfaces()`](../../src/include/part/part.h#L154)                    | 读取曲面定义表                                       |
| [`set_surface(p_definition, p_name)`](../../src/include/part/part.h#L159) | 按名称写入或替换曲面                                 |
| [`delete_surface(p_name)`](../../src/include/part/part.h#L167)            | 按名称移除曲面                                       |
| [`write_inputs(p_out, p_part)`](../../src/include/part/part.h#L181)       | 按原始网格拓扑写入当前节点和单元参数，供计算模型哈希 |

### PartParameters

[C++ 声明](../../src/include/part/part.h#L19) · [Python 类型](../../python/torchfea/part.pyi#L15) · 继承 [`ComponentParameters`](core.md#componentparameters)

-   构造　[`PartParameters(p_nodes)`](../../src/include/part/part.h#L28)
-   张量　`m_nodes`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

| 方法                                                    | 作用                               |
| ------------------------------------------------------- | ---------------------------------- |
| [`validate()`](../../src/include/part/part.h#L31)       | 校验输入的形状、数据类型或取值范围 |
| [`get_node_count()`](../../src/include/part/part.h#L34) | 读取原始节点数量                   |

### SurfaceGroup

[C++ 声明](../../src/include/part/surface/surface.h#L11)

-   值成员　`m_element_name`、`m_element_indices`、`m_face`

| 方法                                                           | 作用                                     |
| -------------------------------------------------------------- | ---------------------------------------- |
| [`operator==()`](../../src/include/part/surface/surface.h#L18) | 按单元块名、行选择和局部面号比较选面条目 |

### Surface

[C++ 声明](../../src/include/part/surface/surface.h#L55) · [Python 类型](../../python/torchfea/surface.pyi#L25) · 继承 [`Component`](core.md#component)

-   共享持有　`m_definition` → `SurfaceDefinition`、`m_faces` → `BaseSurface`
-   弱引用　`m_parent` → `Part`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_parameters`、`set_parameters`、`get_parent`

| 方法与访问范围                                                                  | 作用                                            |
| ------------------------------------------------------------------------------- | ----------------------------------------------- |
| [`get_num_faces()`](../../src/include/part/surface/surface.h#L67)               | 返回命名曲面包含的插值组数                      |
| [`get_face(p_index)`](../../src/include/part/surface/surface.h#L71)             | 按 T3、T6、Q4、Q8 的实际存在顺序取得一个插值组  |
| [`get_triangle_mesh()`](../../src/include/part/surface/surface.h#L75)           | 将面划分为三角形，返回局部节点索引 [triangle,3] |
| [`get_connectivity()`](../../src/include/part/surface/surface.h#L93)            | 按定义顺序返回面节点行，包含二次中间节点        |
| 私有 · [`bind_parent(p_parent)`](../../src/include/part/surface/surface.h#L107) | 保存指向父组件的弱引用，并按需连接下级组件      |

### SurfaceDefinition

[C++ 声明](../../src/include/part/surface/surface.h#L28) · [Python 类型](../../python/torchfea/surface.pyi#L10) · 继承 [`ComponentDefinition`](core.md#componentdefinition)

-   构造　[`SurfaceDefinition(p_groups)`](../../src/include/part/surface/surface.h#L37)
-   值成员　`m_parameters` → `SurfaceParameters`、`m_groups`
-   [通用方法](README.md#通用方法)　`create_component`、`serialize`、`deserialize`

### SurfaceParameters

[C++ 声明](../../src/include/part/surface/surface.h#L22) · [Python 类型](../../python/torchfea/surface.pyi#L8) · 继承 [`EmptyParameters`](core.md#emptyparameters)

命名曲面的空参数记录。

### BaseSurface

[C++ 声明](../../src/include/part/surface/base_surface.h#L117) · 继承 [`Component`](core.md#component)

-   张量　`m_connectivity`、`m_nodes`、`m_shape`、`m_weights`、`m_jacobian`、`m_det_jacobian`、`m_points`、`m_normals`、`m_indices`
-   弱引用　`m_parent` → `Surface`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_parameters`、`prepare`、`get_parent`、`get_definition`、`quadrature`、`get_triangles`

| 方法与访问范围                                                                                               | 作用                                       |
| ------------------------------------------------------------------------------------------------------------ | ------------------------------------------ |
| 受保护 · [`shallow_copy(p_copy, p_device)`](../../src/include/part/surface/base_surface.h#L170)              | 向派生类新建的副本写入设备与基类共享数据   |
| 受保护 · [`make_shape(p_coefficients, p_points)`](../../src/include/part/surface/base_surface.h#L181)        | 在固定自然积分点计算形函数值与自然导数     |
| 受保护 · [`make_rule(p_shape, p_node_count, p_weights)`](../../src/include/part/surface/base_surface.h#L222) | 将预计算形函数和权重组织成积分规则         |
| 私有 · [`bind_parent(p_parent)`](../../src/include/part/surface/base_surface.h#L231)                         | 保存指向父组件的弱引用，并按需连接下级组件 |

### BaseSurfaceDefinition::Type

[C++ 声明](../../src/include/part/surface/base_surface.h#L85)

面单元名称、节点数、分组顺序及面组定义构造函数。

-   值成员　`m_name`、`m_node_count`、`m_order`、`m_create`
-   [通用方法](README.md#通用方法)　`read_fields`

### BaseSurfaceDefinition

[C++ 声明](../../src/include/part/surface/base_surface.h#L28) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   构造　[`BaseSurfaceDefinition(p_elems)`](../../src/include/part/surface/base_surface.h#L38)
-   值成员　`m_elems`
-   [通用方法](README.md#通用方法)　`create_component`、`deserialize`、`register_type`、`_registry`、`write_fields`

### BaseSurfaceParameters

[C++ 声明](../../src/include/part/surface/base_surface.h#L22) · 继承 [`EmptyParameters`](core.md#emptyparameters)

面插值组的参数基类。

### SurfaceQuadrature

[C++ 声明](../../src/include/part/surface/base_surface.h#L110)

-   张量　`m_shape`、`m_weights`

### T3

[C++ 声明](../../src/include/part/surface/t3.h#L53) · 继承 [`BaseSurface`](part.md#basesurface)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`
-   共享持有　`m_definition` → `T3Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`set_parameters`、`quadrature`、`get_triangles`

### T3Definition

[C++ 声明](../../src/include/part/surface/t3.h#L32) · 继承 [`BaseSurfaceDefinition`](part.md#basesurfacedefinition)

-   值成员　`m_parameters` → `T3Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`get_type`

### T3Parameters

[C++ 声明](../../src/include/part/surface/t3.h#L16) · 继承 [`BaseSurfaceParameters`](part.md#basesurfaceparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### T6

[C++ 声明](../../src/include/part/surface/t6.h#L53) · 继承 [`BaseSurface`](part.md#basesurface)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`
-   共享持有　`m_definition` → `T6Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`set_parameters`、`quadrature`、`get_triangles`

### T6Definition

[C++ 声明](../../src/include/part/surface/t6.h#L32) · 继承 [`BaseSurfaceDefinition`](part.md#basesurfacedefinition)

-   值成员　`m_parameters` → `T6Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`get_type`

### T6Parameters

[C++ 声明](../../src/include/part/surface/t6.h#L16) · 继承 [`BaseSurfaceParameters`](part.md#basesurfaceparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### Q4

[C++ 声明](../../src/include/part/surface/q4.h#L53) · 继承 [`BaseSurface`](part.md#basesurface)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`
-   共享持有　`m_definition` → `Q4Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`set_parameters`、`quadrature`、`get_triangles`

### Q4Definition

[C++ 声明](../../src/include/part/surface/q4.h#L32) · 继承 [`BaseSurfaceDefinition`](part.md#basesurfacedefinition)

-   值成员　`m_parameters` → `Q4Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`get_type`

### Q4Parameters

[C++ 声明](../../src/include/part/surface/q4.h#L16) · 继承 [`BaseSurfaceParameters`](part.md#basesurfaceparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`

### Q8

[C++ 声明](../../src/include/part/surface/q8.h#L53) · 继承 [`BaseSurface`](part.md#basesurface)

-   常量　`m_num_nodes_per_elem`、`m_num_gaussian`
-   共享持有　`m_definition` → `Q8Definition`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_parameters`、`set_parameters`、`quadrature`、`get_triangles`

### Q8Definition

[C++ 声明](../../src/include/part/surface/q8.h#L32) · 继承 [`BaseSurfaceDefinition`](part.md#basesurfacedefinition)

-   值成员　`m_parameters` → `Q8Parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`get_type`

### Q8Parameters

[C++ 声明](../../src/include/part/surface/q8.h#L16) · 继承 [`BaseSurfaceParameters`](part.md#basesurfaceparameters)

-   [通用方法](README.md#通用方法)　`clone`、`detached`
