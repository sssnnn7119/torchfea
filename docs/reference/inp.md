# INP 文档、网格和关键字 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/inp.md)

`inp::Part` 表示文件中的零件段，`Part` 表示计算模型中的零件。关键字转换范围见 [模型与装配映射](../guide/inp.md#模型与装配映射)。

| 职责                            | 类型                                                                    |
| ------------------------------- | ----------------------------------------------------------------------- |
| Abaqus 输入文档与模型之间的转换 | [`inp::FeaInp`](inp.md#inpfeainp)                                       |
| 以原始标签查询网格的临时视图    | [`inp::Mesh`](inp.md#inpmesh)                                           |
| 保留源文本的关键字记录          | [`inp::InpRecord`](inp.md#inpinprecord)                                 |
| 按输入顺序持有的记录序列        | [`inp::RecordList`](inp.md#inprecordlist)                               |
| 透传的源文本                    | [`inp::RawRecord`](inp.md#inprawrecord)                                 |
| 节点标签与坐标                  | [`inp::Nodes`](inp.md#inpnodes)                                         |
| 单元标签、类型和连接关系        | [`inp::Elements`](inp.md#inpelements)                                   |
| 标签集合及范围展开              | [`inp::LabelSet`](inp.md#inplabelset)                                   |
| 节点集合                        | [`inp::NodeSet`](inp.md#inpnodeset)                                     |
| 单元集合                        | [`inp::ElementSet`](inp.md#inpelementset)                               |
| 面目标、面号与权重              | [`inp::SurfaceEntry`](inp.md#inpsurfaceentry)                           |
| 面的条目集合                    | [`inp::Surface`](inp.md#inpsurface)                                     |
| 实体截面与材料指派              | [`inp::SolidSection`](inp.md#inpsolidsection)                           |
| 带名称的关键字                  | [`inp::NamedRecord`](inp.md#inpnamedrecord)                             |
| 带名称和子记录的关键字段        | [`inp::NamedBlock`](inp.md#inpnamedblock)                               |
| 零件段                          | [`inp::Part`](inp.md#inppart)                                           |
| 材料段                          | [`inp::Material`](inp.md#inpmaterial)                                   |
| 装配段                          | [`inp::Assembly`](inp.md#inpassembly)                                   |
| 分析步与几何非线性选项          | [`inp::Step`](inp.md#inpstep)                                           |
| 弹性常数                        | [`inp::Elastic`](inp.md#inpelastic)                                     |
| 超弹性模型、阶次与材料常数      | [`inp::Hyperelastic`](inp.md#inphyperelastic)                           |
| 密度记录                        | [`inp::Density`](inp.md#inpdensity)                                     |
| 实例放置与刚体变换              | [`inp::Instance`](inp.md#inpinstance)                                   |
| 静力步时间和增量设置            | [`inp::Static`](inp.md#inpstatic)                                       |
| 一个目标的边界分量范围和数值    | [`inp::BoundaryValue`](inp.md#inpboundaryvalue)                         |
| 边界条件记录                    | [`inp::Boundary`](inp.md#inpboundary)                                   |
| 集中载荷的目标、方向与幅值      | [`inp::NodalForce`](inp.md#inpnodalforce)                               |
| 集中载荷记录                    | [`inp::ConcentratedLoad`](inp.md#inpconcentratedload)                   |
| 分布载荷的目标、类型和幅值      | [`inp::DistributedForce`](inp.md#inpdistributedforce)                   |
| 分布载荷记录                    | [`inp::DistributedLoad`](inp.md#inpdistributedload)                     |
| 基于面的分布载荷                | [`inp::SurfaceLoad`](inp.md#inpsurfaceload)                             |
| 参考节点与耦合面的关联          | [`inp::Coupling`](inp.md#inpcoupling)                                   |
| 运动学耦合分量范围              | [`inp::Kinematic`](inp.md#inpkinematic)                                 |
| 弹簧单元集、刚度与端点分量      | [`inp::Spring`](inp.md#inpspring)                                       |
| 连接器类型与局部方向            | [`inp::ConnectorSection`](inp.md#inpconnectorsection)                   |
| 局部坐标轴及附加转角            | [`inp::Orientation`](inp.md#inporientation)                             |
| 单条多点约束和节点              | [`inp::MpcValue`](inp.md#inpmpcvalue)                                   |
| 多点约束集合                    | [`inp::MultiPointConstraint`](inp.md#inpmultipointconstraint)           |
| 输出类型及频率                  | [`inp::Output`](inp.md#inpoutput)                                       |
| 节点输出变量和目标节点集        | [`inp::NodeOutput`](inp.md#inpnodeoutput)                               |
| 单元输出变量和目标单元集        | [`inp::ElementOutput`](inp.md#inpelementoutput)                         |
| 接触相互作用名称                | [`inp::SurfaceInteraction`](inp.md#inpsurfaceinteraction)               |
| 法向压力与过闭合关系            | [`inp::SurfaceBehavior`](inp.md#inpsurfacebehavior)                     |
| 通用接触段                      | [`inp::GeneralContact`](inp.md#inpgeneralcontact)                       |
| 接触面名称对                    | [`inp::ContactPair`](inp.md#inpcontactpair)                             |
| 参与接触的面集                  | [`inp::ContactInclusions`](inp.md#inpcontactinclusions)                 |
| 面对与相互作用名                | [`inp::ContactProperty`](inp.md#inpcontactproperty)                     |
| 接触属性分配表                  | [`inp::ContactPropertyAssignment`](inp.md#inpcontactpropertyassignment) |

## 类型与成员

### inp::FeaInp

[C++ 声明](../../src/include/inp/inp.h#L14) · [Python 类型](../../python/torchfea/inp.pyi#L7)

-   值成员　`m_content`

| 方法                                                                                                                                                                                     | 作用                                                  |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| [`from_controller(p_controller, p_nlgeom, p_initial_increment, p_minimum_increment, p_maximum_increment, p_maximum_increments, p_native_interactions)`](../../src/include/inp/inp.h#L27) | 从控制器生成 INP 记录树，接收静力步及相互作用导出选项 |
| [`from_inp(p_path)`](../../src/include/inp/inp.h#L36)                                                                                                                                    | 解析文件并保留记录顺序及源文本                        |
| [`to_part(p_name)`](../../src/include/inp/inp.h#L43)                                                                                                                                     | 按名称提取独立零件定义                                |
| [`to_controller(p_create_instance)`](../../src/include/inp/inp.h#L49)                                                                                                                    | 生成控制器，默认导入装配及载荷定义，工况由调用方登记  |
| [`to_inp(p_path)`](../../src/include/inp/inp.h#L54)                                                                                                                                      | 写出当前 INP 文档，原样保留原始记录中内容相同的部分   |

### inp::Mesh

[C++ 声明](../../src/include/inp/mesh.h#L8)

-   构造　[`Mesh(p_content)`](../../src/include/inp/mesh.h#L31)
-   借用　`m_node_blocks`、`m_elements`、`m_node_sets`、`m_element_sets`、`m_surfaces`、`m_sections`

| 方法                                                                 | 作用                                     |
| -------------------------------------------------------------------- | ---------------------------------------- |
| [`get_node_labels()`](../../src/include/inp/mesh.h#L36)              | 按原始块顺序读取节点标签                 |
| [`get_coordinates()`](../../src/include/inp/mesh.h#L41)              | 按源节点块顺序读取 CPU 双精度坐标        |
| [`get_node_set_labels(p_name)`](../../src/include/inp/mesh.h#L47)    | 展开嵌套节点集，返回排序去重的标签       |
| [`get_element_set_labels(p_name)`](../../src/include/inp/mesh.h#L53) | 按名称展开单元集引用，返回排序去重的标签 |

### inp::InpRecord

[C++ 声明](../../src/include/inp/records.h#L18)

-   值成员　`m_source_header`、`m_source_data`、`m_extra_options`、`m_original_render`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`、`to_text`

| 方法与访问范围                                                                    | 作用                               |
| --------------------------------------------------------------------------------- | ---------------------------------- |
| [`bind_source(p_header, p_data, p_options)`](../../src/include/inp/records.h#L49) | 保存原始关键字行、数据行及关联选项 |
| [`get_extra_option(p_name)`](../../src/include/inp/records.h#L55)                 | 查询原始关键字的附加选项           |
| 私有 · [`_render()`](../../src/include/inp/records.h#L78)                         | 按当前结构化字段重建关键字文本     |

### inp::RecordList

[C++ 声明](../../src/include/inp/records.h#L82)

-   独占　`m_records` → `InpRecord`
-   [通用方法](README.md#通用方法)　`to_text`

| 方法与访问范围                                                       | 作用                                         |
| -------------------------------------------------------------------- | -------------------------------------------- |
| [`emplace<T>(p_args)`](../../src/include/inp/records.h#L94)          | 在记录序列末尾构造指定类型并返回引用         |
| [`select<T>()`](../../src/include/inp/records.h#L112)                | 按具体类型筛选当前层的直接子记录，保持原顺序 |
| 私有 · [`select_records<T>()`](../../src/include/inp/records.h#L124) | 按请求的类型及常量限定收集借用指针           |

### inp::RawRecord

[C++ 声明](../../src/include/inp/records.h#L139) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`RawRecord(p_keyword_name, p_text)`](../../src/include/inp/records.h#L152)
-   值成员　`m_keyword_name`、`m_text`
-   [通用方法](README.md#通用方法)　`get_keyword`、`to_text`

### inp::Nodes

[C++ 声明](../../src/include/inp/records.h#L169) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Nodes(p_labels, p_coordinates, p_node_set)`](../../src/include/inp/records.h#L186)
-   张量　`m_labels`、`m_coordinates`
-   值成员　`m_node_set`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::Elements

[C++ 声明](../../src/include/inp/records.h#L220) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Elements(p_element_type, p_labels, p_connectivity, p_element_set)`](../../src/include/inp/records.h#L244)
-   值成员　`m_element_type`、`m_element_set`、`m_node_instance`
-   张量　`m_labels`、`m_connectivity`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::LabelSet

[C++ 声明](../../src/include/inp/records.h#L279) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`LabelSet(p_name, p_members, p_generate, p_instance)`](../../src/include/inp/records.h#L300)
-   值成员　`m_name`、`m_members`、`m_generate`、`m_instance`
-   [通用方法](README.md#通用方法)　`get_header_values`、`get_data_lines`

| 方法                                                           | 作用                             |
| -------------------------------------------------------------- | -------------------------------- |
| [`get_numeric_labels()`](../../src/include/inp/records.h#L320) | 展开数字区间，返回排序去重的标签 |

### inp::NodeSet

[C++ 声明](../../src/include/inp/records.h#L324) · 继承 [`inp::LabelSet`](inp.md#inplabelset)

-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`

### inp::ElementSet

[C++ 声明](../../src/include/inp/records.h#L346) · 继承 [`inp::LabelSet`](inp.md#inplabelset)

-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`

### inp::SurfaceEntry

[C++ 声明](../../src/include/inp/records.h#L369)

-   值成员　`m_target`、`m_face`、`m_weight`

### inp::Surface

[C++ 声明](../../src/include/inp/records.h#L382) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Surface(p_name, p_surface_type, p_entries)`](../../src/include/inp/records.h#L399)
-   值成员　`m_name`、`m_surface_type`、`m_entries`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::SolidSection

[C++ 声明](../../src/include/inp/records.h#L432) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`SolidSection(p_element_set, p_material, p_thickness)`](../../src/include/inp/records.h#L449)
-   值成员　`m_element_set`、`m_material`、`m_thickness`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::NamedRecord

[C++ 声明](../../src/include/inp/records.h#L483) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`NamedRecord(p_name)`](../../src/include/inp/records.h#L492)
-   值成员　`m_name`
-   [通用方法](README.md#通用方法)　`get_known_parameters`、`get_header_values`

### inp::NamedBlock

[C++ 声明](../../src/include/inp/records.h#L511) · 继承 [`inp::NamedRecord`](inp.md#inpnamedrecord)

-   构造　[`NamedBlock(p_name, p_end_name)`](../../src/include/inp/records.h#L524)
-   值成员　`m_content`
-   独占　`m_end` → `InpRecord`
-   [通用方法](README.md#通用方法)　`to_text`

### inp::Part

[C++ 声明](../../src/include/inp/records.h#L533) · 继承 [`inp::NamedBlock`](inp.md#inpnamedblock)

-   构造　[`Part(p_name)`](../../src/include/inp/records.h#L539)
-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::Material

[C++ 声明](../../src/include/inp/records.h#L548) · 继承 [`inp::NamedBlock`](inp.md#inpnamedblock)

-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::Assembly

[C++ 声明](../../src/include/inp/records.h#L561) · 继承 [`inp::NamedBlock`](inp.md#inpnamedblock)

-   构造　[`Assembly(p_name)`](../../src/include/inp/records.h#L567)
-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::Step

[C++ 声明](../../src/include/inp/records.h#L576) · 继承 [`inp::NamedBlock`](inp.md#inpnamedblock)

-   构造　[`Step(p_name, p_nlgeom, p_maximum_increments)`](../../src/include/inp/records.h#L590)
-   值成员　`m_nlgeom`、`m_maximum_increments`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`

### inp::Elastic

[C++ 声明](../../src/include/inp/records.h#L617) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Elastic(p_young_modulus, p_poisson_ratio)`](../../src/include/inp/records.h#L630)
-   值成员　`m_young_modulus`、`m_poisson_ratio`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::Hyperelastic

[C++ 声明](../../src/include/inp/records.h#L647) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Hyperelastic(p_model, p_order, p_constants)`](../../src/include/inp/records.h#L664)
-   值成员　`m_model`、`m_order`、`m_constants`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::Density

[C++ 声明](../../src/include/inp/records.h#L699) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Density(p_value)`](../../src/include/inp/records.h#L708)
-   值成员　`m_value`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::Instance

[C++ 声明](../../src/include/inp/records.h#L722) · 继承 [`inp::NamedBlock`](inp.md#inpnamedblock)

-   构造　[`Instance(p_name, p_part_name, p_translation, p_rotation)`](../../src/include/inp/records.h#L740)
-   值成员　`m_part_name`、`m_translation`、`m_rotation`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

| 方法                                                             | 作用                             |
| ---------------------------------------------------------------- | -------------------------------- |
| [`get_transform_matrix()`](../../src/include/inp/records.h#L776) | 合成实例平移与绕轴旋转的齐次变换 |

### inp::Static

[C++ 声明](../../src/include/inp/records.h#L780) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Static(p_initial_increment, p_time_period, p_minimum_increment, p_maximum_increment)`](../../src/include/inp/records.h#L801)
-   值成员　`m_initial_increment`、`m_time_period`、`m_minimum_increment`、`m_maximum_increment`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::BoundaryValue

[C++ 声明](../../src/include/inp/records.h#L820)

-   值成员　`m_target`、`m_first_dof`、`m_last_dof`、`m_value`

### inp::Boundary

[C++ 声明](../../src/include/inp/records.h#L836) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Boundary(p_values)`](../../src/include/inp/records.h#L845)
-   值成员　`m_values`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::NodalForce

[C++ 声明](../../src/include/inp/records.h#L859)

-   值成员　`m_target`、`m_dof`、`m_magnitude`

### inp::ConcentratedLoad

[C++ 声明](../../src/include/inp/records.h#L872) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`ConcentratedLoad(p_values)`](../../src/include/inp/records.h#L881)
-   值成员　`m_values`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::DistributedForce

[C++ 声明](../../src/include/inp/records.h#L895)

-   值成员　`m_target`、`m_load_type`、`m_magnitude`

### inp::DistributedLoad

[C++ 声明](../../src/include/inp/records.h#L908) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`DistributedLoad(p_values)`](../../src/include/inp/records.h#L917)
-   值成员　`m_values`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::SurfaceLoad

[C++ 声明](../../src/include/inp/records.h#L931) · 继承 [`inp::DistributedLoad`](inp.md#inpdistributedload)

-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::Coupling

[C++ 声明](../../src/include/inp/records.h#L944) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Coupling(p_name, p_reference_node, p_surface)`](../../src/include/inp/records.h#L961)
-   值成员　`m_name`、`m_reference_node`、`m_surface`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`

### inp::Kinematic

[C++ 声明](../../src/include/inp/records.h#L988) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Kinematic(p_first_dof, p_last_dof)`](../../src/include/inp/records.h#L1001)
-   值成员　`m_first_dof`、`m_last_dof`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::Spring

[C++ 声明](../../src/include/inp/records.h#L1018) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Spring(p_element_set, p_stiffness, p_first_dof, p_second_dof)`](../../src/include/inp/records.h#L1039)
-   值成员　`m_element_set`、`m_stiffness`、`m_first_dof`、`m_second_dof`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::ConnectorSection

[C++ 声明](../../src/include/inp/records.h#L1073) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`ConnectorSection(p_element_set, p_connection_type, p_first_orientation, p_second_orientation)`](../../src/include/inp/records.h#L1094)
-   值成员　`m_element_set`、`m_connection_type`、`m_first_orientation`、`m_second_orientation`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::Orientation

[C++ 声明](../../src/include/inp/records.h#L1129) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Orientation(p_name, p_first_axis, p_second_axis, p_rotation_axis, p_additional_angle)`](../../src/include/inp/records.h#L1154)
-   值成员　`m_name`、`m_first_axis`、`m_second_axis`、`m_rotation_axis`、`m_additional_angle`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::MpcValue

[C++ 声明](../../src/include/inp/records.h#L1189)

-   值成员　`m_constraint_type`、`m_nodes`

### inp::MultiPointConstraint

[C++ 声明](../../src/include/inp/records.h#L1199) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`MultiPointConstraint(p_values)`](../../src/include/inp/records.h#L1208)
-   值成员　`m_values`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::Output

[C++ 声明](../../src/include/inp/records.h#L1222) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`Output(p_output_type, p_frequency)`](../../src/include/inp/records.h#L1235)
-   值成员　`m_output_type`、`m_frequency`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`

### inp::NodeOutput

[C++ 声明](../../src/include/inp/records.h#L1262) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`NodeOutput(p_variables, p_node_set)`](../../src/include/inp/records.h#L1275)
-   值成员　`m_variables`、`m_node_set`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::ElementOutput

[C++ 声明](../../src/include/inp/records.h#L1308) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`ElementOutput(p_variables, p_element_set)`](../../src/include/inp/records.h#L1321)
-   值成员　`m_variables`、`m_element_set`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`、`get_data_lines`

### inp::SurfaceInteraction

[C++ 声明](../../src/include/inp/records.h#L1354) · 继承 [`inp::NamedRecord`](inp.md#inpnamedrecord)

-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::SurfaceBehavior

[C++ 声明](../../src/include/inp/records.h#L1367) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`SurfaceBehavior(p_pressure_overclosure)`](../../src/include/inp/records.h#L1376)
-   值成员　`m_pressure_overclosure`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_known_parameters`、`get_header_values`

### inp::GeneralContact

[C++ 声明](../../src/include/inp/records.h#L1403) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   [通用方法](README.md#通用方法)　`get_keyword`

### inp::ContactPair

[C++ 声明](../../src/include/inp/records.h#L1413)

-   值成员　`m_first_surface`、`m_second_surface`

### inp::ContactInclusions

[C++ 声明](../../src/include/inp/records.h#L1423) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`ContactInclusions(p_pairs)`](../../src/include/inp/records.h#L1432)
-   值成员　`m_pairs`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`

### inp::ContactProperty

[C++ 声明](../../src/include/inp/records.h#L1446)

-   值成员　`m_first_surface`、`m_second_surface`、`m_interaction`

### inp::ContactPropertyAssignment

[C++ 声明](../../src/include/inp/records.h#L1459) · 继承 [`inp::InpRecord`](inp.md#inpinprecord)

-   构造　[`ContactPropertyAssignment(p_assignments)`](../../src/include/inp/records.h#L1468)
-   值成员　`m_assignments`
-   [通用方法](README.md#通用方法)　`get_keyword`、`get_data_lines`
