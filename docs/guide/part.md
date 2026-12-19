# 零件、实体单元与曲面

[说明书目录](../README.md) · [整体流程](workflow.md) · [装配与自由度](assembly.md) · [材料与能量](materials.md) · [类与方法](../reference/part.md)

`Part` 保存零件局部坐标系中的网格。引用同一零件的多个 `Instance` 共享网格、单元积分数据和曲面积分数据。各实例独立保存放置参数和位移区间。`Part` 提供单元连接关系查询，[Instance](assembly.md) 提供装配坐标系中的节点位置与位移查询。

## 四面体的体积与斜面面积

算例输入 4 个顶点，初始化时生成 6 个边中点，准备时计算体积与面积积分所需的参考几何量。

```python
import torch
import torchfea as fe

controller = fe.FEAController()
mesh = fe.PartDefinition(
    fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    order=2,
)
law = fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.25))
mesh.add_element(fe.C3D4Definition([[0, 1, 2, 3]], law), "solid")
mesh.add_node_set([0, 1], "edge")
mesh.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "inclined")
controller.definition.add_part(mesh, "P")
controller.definition.add_instance(fe.InstanceDefinition("P"), "body")

assembly = controller.initialize()
part = assembly.get_part("P")
block = part.get_element("solid")
face = part.get_surface("inclined")
assert part.nodes.shape == (4, 3)
assert part.get_reference_nodes().shape == (10, 3)
assert part.get_node_set("edge").tolist() == [0, 1, 4]
assert isinstance(block, fe.C3D10)

assembly.prepare()
volume = block.get_weights().sum()
area = sum(
    (face.get_det_jacobian(i) * face.get_weights(i)).sum()
    for i in range(face.get_group_count())
)
assert torch.isclose(volume, volume.new_tensor(1 / 6))
assert torch.isclose(area, area.new_tensor(3**0.5 / 2))
```

实体单元的 `get_weights()` 已经包含参考体积映射。曲面的 `get_weights(i)` 返回自然积分权重，与 `get_det_jacobian(i)` 相乘得到参考面积权重。

## 对象关系

下图中实线表示 C++ 本体通过 `shared_ptr` 持有子对象，虚线表示子对象通过 `get_parent()` 返回的弱引用。箭头上的名称是查询入口。定义树按名称保存初始模型，本体树保存本次初始化实际采用的网格。

```mermaid
flowchart LR
    A[Assembly] -->|get_part| P[Part]
    P -->|get_element| E[BaseElement]
    P -->|get_surface| S[Surface]
    S -->|get_face| G[BaseSurface]
    E -->|Element3D.get_material| M[MaterialsBase]
    E -->|Element3D.get_energy| W[ElementEnergy]
    P -.-> A
    E -.-> P
    S -.-> P
    G -.-> S
    M -.-> E
    W -.-> E
```

| C++ 本体继承关系                                              | 对应定义与参数                                                                    | 职责                                       |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------ |
| `Component → Part`                                            | `PartDefinition`、`PartParameters`                                                | 保存节点，组织单元块、节点集和命名曲面     |
| `Component + EnergyProvider → BaseElement → Element3D → C3D*` | `ElementDefinition → Element3DDefinition → C3D*Definition`，参数类沿用同样层次    | 把零件局部位移转换成积分点响应、内力和切线 |
| `Component → Surface`                                         | `SurfaceDefinition`、`SurfaceParameters`                                          | 将一个曲面名解析成一个或多个插值组         |
| `Component → BaseSurface → T3 / T6 / Q4 / Q8`                 | `BaseSurfaceDefinition`、`BaseSurfaceParameters` 分别派生出各插值类型的定义和参数 | 在同种插值的面上批量计算积分数据           |

定义基类为 `ComponentDefinition`。零件的连续输入是 `PartParameters.m_nodes`。单元和曲面目前沿用 `EmptyParameters`，其 `get_parameters()` 返回对应的空记录。材料的连续输入由[各材料及附加能量](materials.md)分别管理。

## 零件创建、编辑与查询

### 定义阶段

[PartDefinition](../../src/include/part/part.h) 的构造参数是初始节点和插值阶次。内核中的节点号、单元块内行号、局部面号都从 0 开始。单元连接表使用零件节点号，曲面和材料分区使用块内行号。

| 操作         | C++ 方法                                              | 用途                                                                                                      |
| ------------ | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 登记         | `add_element`、`add_node_set`、`add_surface`          | 先传实体，再传可选名称。返回实际名称，同一类内名称唯一                                                    |
| 读出         | `get_elements`、`get_node_sets`、`get_surfaces`       | 只读访问原始定义表。Python 端可用 `get_element(name)`、`get_node_set(name)`、`get_surface(name)` 按名读取 |
| 写入         | `set_element`、`set_node_set`、`set_surface`          | 在指定名称下新增或替换定义。Python 端可以修改定义的 `elements`、`node_sets`、`surfaces` 字典              |
| 删除         | `delete_element`、`delete_node_set`、`delete_surface` | 删除具名输入。删除单元块时一并调整引用它的曲面                                                            |
| 实例化与归档 | `create_component()`、`serialize()`、`deserialize()`  | 从定义创建零件并绑定子对象，或保存和恢复原始定义。生成的中点和外表面由初始化重建                          |

`PartParameters.validate()` 检查浮点坐标的形状为 `[N₀,3]`，`get_node_count()` 返回输入行数。构造和 `clone()` 复制 CPU 张量并保留计算图，`detached()` 提供脱离原计算图的副本。构建零件时按当前梯度模式选择对应方式。

### 初始化与二次节点

[Part 的构造函数](../../src/kernel/part/part.cpp)先处理升阶，再创建其余单元和命名曲面。令 `N₀` 为输入节点数，`N` 为实际计算节点数。

-   `order=1` 保留输入单元类型。直接输入二次单元时，中间节点与顶点都在原始节点表中。
-   `order>1` 将 C3D4、C3D6、C3D8 分别转换为 C3D10、C3D15、C3D20。材料、分区、附加能量、单元行序和块名沿用原定义。
-   各一次单元定义用 `create_quadratic()` 选择目标单元。二次单元定义用 `get_midside_nodes()` 提供角点数与局部边序。`Part` 统一分配跨块的中间节点编号。
-   全零件按两端点编号较小者在前的规则识别同一条边。已有二次单元的共边可复用中点。新中点按端点对的字典序追加到节点表，连接表内则按各单元的局部边序排列。
-   `Part.m_midpoint_edges` 只记录新中点的源端点对。取参考坐标或调用 `prepare()` 时，按两端点坐标的均值生成新坐标，导数沿平均运算传回两个端点。当节点集包含一条升阶边的两个端点时，对应中点也加入工作节点集。

| 零件本体方法                                           | 返回或作用                                                                                                         | 使用时机                                                      |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| `get_definition()`                                     | 初始化采用的定义快照                                                                                               | 检查原始网格及阶次                                            |
| `get_nodes()`、`get_parameters()`                      | 分别返回输入坐标 `[N₀,3]` 的副本和包含它的参数记录                                                                 | 读取建模坐标或选取设计变量。Python 的 `part.nodes` 等价于前者 |
| `get_node_count()`、`get_reference_nodes()`            | `N` 和包含全部中点的双精度坐标 `[N,3]`                                                                             | 初始化完成即可查询。准备时将整表存入 `Part.m_nodes`           |
| `get_node_set(name)`、`get_node_sets()`                | 一个或全部工作节点集，包含升阶补入的中点                                                                           | 边界、耦合或可视化选点                                        |
| `get_element(name)`、`get_surface(name)`               | 具名工作单元块或曲面                                                                                               | 升阶后查看实际单元类型与面连接                                |
| `get_surface_connectivity(name)`、`get_surfaces(name)` | 前者按选择顺序返回各面的节点行，后者在 C++ 中返回同名曲面的只读插值组列表                                          | 前者便于导出混合曲面，后者用于批量积分                        |
| `prepare()`、`shallow_copy(device)`                    | 先计算节点表，再准备单元和曲面。浅拷贝共享只读定义、中点边表和节点集，按设备共享或迁移已准备的张量，重新绑定子对象 | 手动后处理时用 `assembly.prepare()`。求解器使用自己的装配副本 |

`Part::set_required_DoFs(mask)` 逐块标记零件的局部自由度。`set_node_dofs(rows, mask)` 激活指定节点的三个平移分量，`set_surface_dofs(name, mask)` 对选中面的各组调用同一逻辑。每个实例在装配中有独立偏移，见[装配与编号](assembly.md)。

## 实体单元

[BaseElement](../../src/include/part/elements/base.h) 约定了连接、编号和能量接口。[Element3D](../../src/include/part/elements/dimension3/element_3d.h) 负责三维等参映射、材料积分和稀疏装配。具体单元类确定节点数、局部面序和积分规则。

| 类                                                           | 形状       | 每单元节点数 | 积分点数 | 局部面           |
| ------------------------------------------------------------ | ---------- | -----------: | -------: | ---------------- |
| [C3D4](../../src/kernel/part/elements/dimension3/c3d4.cpp)   | 一次四面体 |            4 |        1 | 4 个 T3          |
| [C3D10](../../src/kernel/part/elements/dimension3/c3d10.cpp) | 二次四面体 |           10 |        4 | 4 个 T6          |
| [C3D6](../../src/kernel/part/elements/dimension3/c3d6.cpp)   | 一次楔体   |            6 |        2 | 2 个 T3，3 个 Q4 |
| [C3D15](../../src/kernel/part/elements/dimension3/c3d15.cpp) | 二次楔体   |           15 |        9 | 2 个 T6，3 个 Q8 |
| [C3D8](../../src/kernel/part/elements/dimension3/c3d8.cpp)   | 一次六面体 |            8 |        8 | 6 个 Q4          |
| [C3D20](../../src/kernel/part/elements/dimension3/c3d20.cpp) | 二次六面体 |           20 |       27 | 6 个 Q8          |

### 拓扑与编号

每个块的 `ElementDefinition.m_elems` 是 `[E,A]` 的连接表，`E` 为块内单元数，`A` 为每单元节点数，`Q` 为每单元积分点数。Python 用 `block.definition.elems` 读取。各具体定义的 `create_component()` 创建对应单元类型。材料与附加能量在块上[按名登记](materials.md)。

-   `get_num_elements()` 和 `get_num_nodes_per_element()` 分别返回 `E`、`A`。`get_surface_nodes()` 给出局部面对应的**连接表列号**，用这些列去索引某个单元行，才得到零件节点号。
-   `get_local_rgc_indices()` 给出 `ElementDofs`，包含展平的索引和形状 `[E,A,3]`。`BaseElement::index_tensor()` 把它转成整数张量。节点 `i` 对应 `[3i,3i+1,3i+2]`。Python 直接返回张量。
-   `quadrature()` 返回只读 `SolidQuadrature`。其中有形函数 `[Q,A]`、自然坐标导数 `[Q,A,3]`、二阶导数 `[Q,A,3,3]` 和自然权重 `[Q]`。内核用 `make_shape()`、`make_shape_hessians()` 预计算固定插值表，用 `make_rule()` 生成张量。
-   `shallow_copy(device)` 保留具体单元类型。受保护的同名重载共享局部编号，复制材料与附加能量本体，按设备处理几何缓存。

### 积分点与后处理

[Element3D::prepare()](../../src/kernel/part/elements/dimension3/element_3d.cpp) 从参考节点计算映射矩阵、形函数梯度和积分权重，建立稀疏索引，并准备材料和附加能量。每个积分点都要求参考映射行列式为正。出现 `Nonpositive reference volume` 时，先核对连接次序，再检查退化单元和二次节点位置。

| 查询方法                                                               | 结果形状      | 物理含义                                             |
| ---------------------------------------------------------------------- | ------------- | ---------------------------------------------------- |
| `get_gaussian_points()`                                                | `[E,Q,3]`     | 零件坐标系中的参考积分点，初始化完成即可查询         |
| `get_shape_functions()`                                                | `[Q,A]`       | 从单元节点值插值到积分点的系数                       |
| `get_jacobian()`                                                       | `[E,Q,3,3]`   | 参考坐标对自然坐标的导数                             |
| `get_gradients()`                                                      | `[E,Q,A,3]`   | 形函数对参考坐标的一阶导数                           |
| `get_shape_hessians()`                                                 | `[E,Q,A,3,3]` | 形函数对参考坐标的二阶导数，包含等参映射的曲率修正   |
| `get_weights()`                                                        | `[E,Q]`       | 自然权重乘参考映射行列式，求和得到块的参考体积       |
| `get_nodal_volumes()`                                                  | 一对等长向量  | 去重后的零件局部节点号和形函数体积分，供体力分配使用 |
| `get_deformation_gradient(u)`                                          | `[E,Q,3,3]`   | 变形梯度，单位阵加位移对参考坐标的梯度               |
| `get_strain_energy_density(u)`                                         | `[E,Q]`       | 每单位参考体积的材料能量密度                         |
| `get_first_piola_stress(u)`、`get_first_piola_stress_from_gradient(F)` | `[E,Q,3,3]`   | 第一 Piola–Kirchhoff 应力。已有变形梯度时用后者      |

调用 `prepare()` 后，表中的全部几何和响应查询均可使用。`u` 是整个零件的局部位移，形状为 `[N,3]` 或 `[3N]`，与单元同设备、双精度。以下代码接续四面体算例，验证零位移对应的应力为零。后处理收敛解时，`gc` 取 `result.gc`，后续步骤相同。

```python
gc = assembly.get_initial_gc()
rgc = assembly.gc_to_rgc(gc)
instance = assembly.get_instance("body")
u = instance.get_local_displacement(rgc)
solid = instance.get_part().get_element("solid")
F = solid.get_deformation_gradient(u)
P = solid.get_first_piola_stress_from_gradient(F)
torch.testing.assert_close(P, torch.zeros_like(P))

# Transform the integration points from part coordinates to assembly coordinates.
points = solid.get_gaussian_points() @ instance.get_rotation_matrix().T
points = points + instance.get_translation()
```

[EnergyProvider](../../src/include/energy_provider.h) 的三个入口与上表使用同一局部位移。`get_potential_energy(u)` 返回块的总势能标量，包含材料积分与附加能量。`get_force(u)` 返回 `ForceContribution` 的力索引和值，共 `3EA` 项，可含重复索引。`get_force_and_tangent(u)` 再给出 `ForceAndTangent` 中的 COO 行列号 `[2,K]` 与系数 `[K]`。单元块内相同有序节点对的 3×3 切线块已合并，后续由实例转到装配坐标系。

## 命名曲面与插值组

[SurfaceDefinition](../../src/include/part/surface/surface.h) 使用 Abaqus 的单元面选择方式。一个 `SurfaceGroup` 包含单元块名、块内行号列表和局部面号。开头的 `("solid", [0], 2)` 选择第一个四面体的 S3 面。Python 可用 `add_group(name, rows, face)` 追加选择。C++ 的 `serialize()` 与 `deserialize()` 按顺序保存和读取这些选择，`create_component(part)` 依据工作网格解析连接。

T3、T6、Q4、Q8 共用 [`BaseSurfaceDefinition::serialize()`](../../src/kernel/part/surface/base_surface.cpp)。单独写出插值组时，先写类型名和面数，再逐行记录零件局部节点号。读取时按注册名称创建对应的面组。模型文件保存 `SurfaceDefinition` 中的选面信息，加载后按网格重建插值组。

每个零件自动生成 `part_extern`。内核跨所有块统计面的出现次数，以包括中点在内的节点集合判断同一面，只保留出现一次的面。输出时仍按单元的面节点序排列。

### 选择顺序与积分顺序

-   按选择顺序导出时，用 `Part.get_surface_connectivity(name)` 或 C++ 的 `Surface::get_connectivity()`。连接表支持混合行宽。
-   按插值类型积分时，[分组函数](../../src/kernel/part/surface/surfaces.cpp)按 `BaseSurfaceDefinition::register_type<D>(order)` 指定的 T3、T6、Q4、Q8 顺序输出含面的组，各组内部维持输入顺序。C++ 的 `get_num_faces()` 和 Python 的 `get_group_count()` 都统计**插值组数**。C++ 用 `get_face(i)` 取得一个组，Python 用组号 `i` 查询张量。
-   绘图时，各面单元通过 `get_triangles()` 提供局部三角形索引，`get_triangle_mesh()` 给出 `[三角形数,3]` 的零件局部节点号。它按插值组和局部三角形次序展开，二次面也使用中间节点。

| 插值类                                     | 每面节点数 | 每个面的积分点数 | 每个面导出的三角形数 |
| ------------------------------------------ | ---------: | ---------------: | -------------------: |
| [T3](../../src/kernel/part/surface/t3.cpp) |          3 |                1 |                    1 |
| [T6](../../src/kernel/part/surface/t6.cpp) |          6 |                3 |                    4 |
| [Q4](../../src/kernel/part/surface/q4.cpp) |          4 |                4 |                    2 |
| [Q8](../../src/kernel/part/surface/q8.cpp) |          8 |                9 |                    6 |

对于本页的二次四面体，外表面包含 4 个 T6 面。每个面可划分为 4 个三角形。用完整参考坐标索引三角形的顶点，保留升阶生成的边中点。

```python
triangles = part.get_surface("part_extern").get_triangle_mesh()
vertices = part.get_reference_nodes()[triangles]
assert vertices.shape == (16, 3, 3)
```

### 面积分数据

`Surface.prepare()` 逐组调用 [BaseSurface::prepare()](../../src/kernel/part/surface/base_surface.cpp)。各具体类通过 `make_shape()` 和 `make_rule()` 建立积分表，`quadrature()` 返回 `SurfaceQuadrature`，其中 `m_shape` 的形状为 `[Q,3,A]`，中间一维依次为形函数值及两个自然坐标方向的一阶导数。以下 `B`、`A`、`Q` 分别代表组内面数、每面节点数和每个面的积分点数。

| Python 查询           | C++ 组字段       | 形状与含义                                    |
| --------------------- | ---------------- | --------------------------------------------- |
| `get_connectivity(i)` | `m_connectivity` | `[B,A]`，面上的零件节点号                     |
| `get_points(i)`       | `m_points`       | `[B,Q,3]`，参考积分点位置                     |
| `get_jacobian(i)`     | `m_jacobian`     | `[B,Q,3,2]`，两列分别是两个切向量             |
| `get_normals(i)`      | `m_normals`      | `[B,Q,3]`，两切向量的叉积，保留朝向和面积因子 |
| `get_det_jacobian(i)` | `m_det_jacobian` | `[B,Q]`，上述叉积的模长                       |
| `get_weights(i)`      | `m_weights`      | `[Q]`，自然积分权重                           |

面组还保留参考节点 `m_nodes` 与局部位移索引 `m_indices`，形状均为 `[B,A,3]`。曲面的 `shallow_copy(device)` 逐组复制本体，由 `BaseSurface` 的同名重载处理组内几何张量。同一零件的多个实例和[压力、接触载荷](loads.md)可复用这份数据。具体放置由实例处理。更多示例见[网格查询测试](../../tests/python/test_part_queries.py)、[实体积分测试](../../tests/cpp/test_solid_elements.cpp)与[曲面测试](../../tests/cpp/test_surfaces.cpp)。
