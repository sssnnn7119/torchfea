# 类与方法索引

[说明书目录](../README.md) · [继承与持有关系](../guide/controller.md) · [接口对应关系](../guide/interfaces.md)

本索引覆盖 `src/include`、`modules` 和 `applications/torchfea` 头文件中定义的类、结构体和枚举。本体、定义和参数按职责分组。类型名链接到成员表，基类链接指向继承方法。C++ 声明与 Python 类型链接提供完整签名。

| 领域                                     | 类型数 | 主要入口                                                                                                                                                                                                                                                            |
| ---------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [控制器与公共协议](core.md)              | 10     | [`FEAController`](core.md#feacontroller) · [`TaggedDefinition`](core.md#taggeddefinition) · [`TaskScheduler`](solver.md#taskscheduler) · [`Component`](core.md#component) · [`AssemblyMember`](core.md#assemblymember) · [`EnergyProvider`](core.md#energyprovider) |
| [装配、实例与约束](assembly.md)          | 27     | [`Assembly`](assembly.md#assembly) · [`Instance`](assembly.md#instance) · [`ReferencePoint`](assembly.md#referencepoint) · [`Couple`](assembly.md#couple) · [`Rotation`](assembly.md#rotation)                                                                      |
| [工况、载荷与接触](loads.md)             | 45     | [`WorkCondition`](loads.md#workcondition) · [`BaseLoad`](loads.md#baseload) · [`Pressure`](loads.md#pressure) · [`Contact`](loads.md#contact)                                                                                                                       |
| [零件、选面与插值](part.md)              | 24     | [`Part`](part.md#part) · [`Surface`](part.md#surface) · [`BaseSurface`](part.md#basesurface)                                                                                                                                                                        |
| [单元与积分数据](elements.md)            | 26     | [`BaseElement`](elements.md#baseelement) · [`Element3D`](elements.md#element3d) · [`C3D4`](elements.md#c3d4)                                                                                                                                                        |
| [材料、附加能量与拓扑优化](materials.md) | 39     | [`MaterialsBase`](materials.md#materialsbase) · [`NeoHookean`](materials.md#neohookean) · [`ElementEnergy`](materials.md#elementenergy) · [`topology::WeightedMaterial`](materials.md#topologyweightedmaterial)                                                     |
| [静力求解、线性代数与灵敏度](solver.md)  | 10     | [`StaticImplicitSolver`](solver.md#staticimplicitsolver) · [`StaticResult`](solver.md#staticresult) · [`SparseSolver`](solver.md#sparsesolver) · [`StaticSensitivityAnalyzer`](solver.md#staticsensitivityanalyzer)                                                 |
| [INP 文档、网格和关键字](inp.md)         | 48     | [`inp::FeaInp`](inp.md#inpfeainp) · [`inp::Mesh`](inp.md#inpmesh) · [`inp::InpRecord`](inp.md#inpinprecord)                                                                                                                                                         |
| [存档、旧模型与命令行](archive.md)       | 5      | [`archive::Writer`](archive.md#archivewriter) · [`archive::Reader`](archive.md#archivereader) · [`compat::Record`](archive.md#compatrecord) · [`cli::Arguments`](archive.md#cliarguments)                                                                           |

## 通用方法

各页列出本类直接声明的方法。相同参数的可写和只读重载合并展示。构造一栏列出接受业务输入的构造函数，默认构造、复制、移动、赋值和析构细节见头文件。字段按 C++ 的实际存储方式分组，公开读写入口以方法表和声明中的访问级别为准。`std::enable_shared_from_this` 提供对象自身的共享与弱引用，继承列表聚焦领域基类。

| 方法                       | 作用                                                                                                      |
| -------------------------- | --------------------------------------------------------------------------------------------------------- |
| `_evaluate`                | 按调用方需要计算力或同时计算力与切线                                                                      |
| `_get_required_rgc_dofs`   | 提供本组件所占的完整坐标数                                                                                |
| `bind_parent`              | 保存指向父组件的弱引用，并按需连接下级组件                                                                |
| `check_values`             | 校验工况中载荷参数的张量类型、维度与长度                                                                  |
| `clone`                    | 参数复制各张量并保留计算图。定义递归复制子定义并按梯度模式复制参数                                        |
| `create_component`         | 按具体定义生成独立快照，创建本体并绑定父子关系                                                            |
| `_create_component`        | 私有构造入口，沿冻结的定义树创建子组件，同一树内共享只读定义                                              |
| `deserialize`              | 从存档恢复当前对象。多态定义基类按类型名查询注册表                                                        |
| `detached`                 | 创建独立参数，张量脱离原计算图                                                                            |
| `detached_copy`            | 返回脱离计算图的独立载荷快照，保留具体参数类型                                                            |
| `get_data_lines`           | 生成关键字下的数据行                                                                                      |
| `get_definition`           | 读取本体保留的只读定义。控制器提供下一次构建使用的源定义                                                  |
| `get_force`                | 返回组装前的力索引和力值                                                                                  |
| `get_force_and_tangent`    | 一次求值返回力与一致切线。附加能量项返回单元局部张量                                                      |
| `get_header_values`        | 按导出顺序返回选项名和可选值                                                                              |
| `get_keyword`              | 返回 Abaqus 关键字名                                                                                      |
| `get_known_parameters`     | 列出本记录解析的关键字选项                                                                                |
| `get_parameters`           | 返回组件构建时的参数副本，保留张量的计算图                                                                |
| `get_parent`               | 返回父组件弱引用，根装配返回空引用                                                                        |
| `get_potential_energy`     | 计算当前位移下该组件的标量势能                                                                            |
| `get_surface_nodes`        | 取得各局部面的单元节点顺序                                                                                |
| `get_triangles`            | 返回当前面单元的局部三角剖分索引                                                                          |
| `get_type`                 | 返回具体类型的 `m_type` 名称，供存档和 C 接口共用                                                         |
| `interpolate_parameters`   | 按当前载荷类型和加载比例生成本次试算的参数                                                                |
| `material_Constitutive_C3` | 返回第一类 Piola 应力和可选的一致材料切线                                                                 |
| `prepare`                  | 按组件依赖关系准备几何、材料或装配数据                                                                    |
| `quadrature`               | 读取该插值类型共用的自然积分规则                                                                          |
| `read_fields`              | 从类型标签之后读取字段。实体单元填充新建的空块，其他类型返回具体定义                                      |
| `register_type`            | 在定义基类登记具体定义及其读取方法，面单元用 `register_type<D>(order)` 指定分组顺序。重复登记返回 `false` |
| `_registry`                | 定义基类的私有类型注册表，在首次使用时初始化                                                              |
| `serialize`                | 写入当前记录及子记录。`TaggedDefinition` 统一写入多态定义的类型名                                         |
| `set_required_DoFs`        | 更新独立自由度掩码，保留参与计算的坐标并消去受约束坐标                                                    |
| `shallow_copy`             | 在目标设备建立同类副本，同设备共享只读张量，跨设备迁移                                                    |
| `strain_energy_density_C3` | 由变形梯度计算单位参考体积的储能                                                                          |
| `to_text`                  | 渲染一条记录或整个记录序列的文本                                                                          |
| `write_fields`             | 写入类型标签后的字段，递归保存子定义                                                                      |

## Python 属性与方法

| 对象                                                                                             | 入口                                                                          | 作用                                                     |
| ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- | -------------------------------------------------------- |
| [Component](../../python/torchfea/component.pyi)                                                 | `definition`、`parameters`、`device`                                          | 读取定义快照、参数副本和计算设备。在源定义中修改模型参数 |
| [FEAController](../../python/torchfea/controller.pyi)                                            | `definition`、`assembly`、`solver`                                            | 取得模型定义、装配与静力求解器                           |
| [StaticSensitivityAnalyzer](../../python/torchfea/sensitivity.pyi)                               | `fe.StaticSensitivityAnalyzer(definition, results)`                           | 从模型定义和结果建立独立分析器                           |
| [Part](../../python/torchfea/part.pyi) · [Instance](../../python/torchfea/assembly/instance.pyi) | `nodes`                                                                       | 分别返回原始局部坐标和放置后的全局坐标                   |
| [ElementDefinition](../../python/torchfea/elements/base.pyi)                                     | `set_materials()`、`delete_material()`、`material`                            | 指派材料、删除指定材料或全部材料、读取单个材料定义       |
| [Element3D](../../python/torchfea/elements/dimension3/element_3d.pyi)                            | `material`、`materials`、`energies`                                           | 读取单个材料、具名材料表和附加能量表                     |
| [SurfaceDefinition](../../python/torchfea/surface.pyi)                                           | `add_group(element_name, element_indices, face)`                              | 追加一个单元块的面选择                                   |
| [Surface](../guide/part.md#面积分数据)                                                           | `get_group_count()`、`get_points(i)`、`get_normals(i)`、`get_det_jacobian(i)` | 读取插值组数以及每组的积分点、带面积因子的法向和面积因子 |
| [WorkCondition](../../python/torchfea/assembly/work_condition.pyi)                               | `set_load_parameters(name, parameters)`                                       | 在本工况中登记或替换指定载荷的绝对目标                   |
| [System](../../python/torchfea/assembly/assembly.pyi)                                            | `stiffness`                                                                   | 用 COO 索引和值构造合并重复项的稀疏切线                  |
| [StaticResult](../../python/torchfea/solver/static/result.pyi)                                   | `model_hash`、`converged`、`gc`、`work_condition`                             | 查询模型标识、收敛状态及收敛解的位移和工况               |

材料本体的 `mu`、`kappa`、`E` 等属性与对应的 `get_*()` 方法返回同一物理量。加权材料和附加能量的 `material_ratio`、`penalty_factor` 分别表示材料比例和惩罚系数。参数更新与场量查询见[材料与能量](../guide/materials.md)。

## 按类名查找

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [V](#v) · [W](#w) · [Y](#y)

### A

[`cli::Arguments`](archive.md#cliarguments) · [`ArrudaBoyce`](materials.md#arrudaboyce) · [`ArrudaBoyceDefinition`](materials.md#arrudaboycedefinition) · [`ArrudaBoyceParameters`](materials.md#arrudaboyceparameters) · [`Assembly`](assembly.md#assembly) · [`inp::Assembly`](inp.md#inpassembly) · [`AssemblyDefinition`](assembly.md#assemblydefinition) · [`AssemblyMember`](core.md#assemblymember) · [`AssemblyParameters`](assembly.md#assemblyparameters)

### B

[`SparseSolver::Backend`](solver.md#sparsesolverbackend) · [`BaseBoundary`](assembly.md#baseboundary) · [`BaseConstraint`](assembly.md#baseconstraint) · [`BaseElement`](elements.md#baseelement) · [`BaseLoad`](loads.md#baseload) · [`LoadDefinition::Registration`](loads.md#loaddefinitionregistration) · [`BaseSurface`](part.md#basesurface) · [`BaseSurfaceDefinition::Type`](part.md#basesurfacedefinitiontype) · [`BaseSurfaceDefinition`](part.md#basesurfacedefinition) · [`BaseSurfaceParameters`](part.md#basesurfaceparameters) · [`BodyForce`](loads.md#bodyforce) · [`BodyForceDefinition`](loads.md#bodyforcedefinition) · [`BodyForceParameters`](loads.md#bodyforceparameters) · [`inp::Boundary`](inp.md#inpboundary) · [`BoundaryCondition`](assembly.md#boundarycondition) · [`BoundaryConditionDefinition`](assembly.md#boundaryconditiondefinition) · [`BoundaryConditionParameters`](assembly.md#boundaryconditionparameters) · [`BoundaryConditionRp`](assembly.md#boundaryconditionrp) · [`BoundaryConditionRpDefinition`](assembly.md#boundaryconditionrpdefinition) · [`BoundaryConditionRpParameters`](assembly.md#boundaryconditionrpparameters) · [`BoundaryDefinition`](assembly.md#boundarydefinition) · [`BoundaryParameters`](assembly.md#boundaryparameters) · [`inp::BoundaryValue`](inp.md#inpboundaryvalue)

### C

[`C3D10`](elements.md#c3d10) · [`C3D10Definition`](elements.md#c3d10definition) · [`C3D10Parameters`](elements.md#c3d10parameters) · [`C3D15`](elements.md#c3d15) · [`C3D15Definition`](elements.md#c3d15definition) · [`C3D15Parameters`](elements.md#c3d15parameters) · [`C3D20`](elements.md#c3d20) · [`C3D20Definition`](elements.md#c3d20definition) · [`C3D20Parameters`](elements.md#c3d20parameters) · [`C3D4`](elements.md#c3d4) · [`C3D4Definition`](elements.md#c3d4definition) · [`C3D4Parameters`](elements.md#c3d4parameters) · [`C3D6`](elements.md#c3d6) · [`C3D6Definition`](elements.md#c3d6definition) · [`C3D6Parameters`](elements.md#c3d6parameters) · [`C3D8`](elements.md#c3d8) · [`C3D8Definition`](elements.md#c3d8definition) · [`C3D8Parameters`](elements.md#c3d8parameters) · [`Component`](core.md#component) · [`ComponentDefinition`](core.md#componentdefinition) · [`ComponentParameters`](core.md#componentparameters) · [`inp::ConcentratedLoad`](inp.md#inpconcentratedload) · [`ConcentrateForce`](loads.md#concentrateforce) · [`ConcentrateForceDefinition`](loads.md#concentrateforcedefinition) · [`ConcentrateForceParameters`](loads.md#concentrateforceparameters) · [`inp::ConnectorSection`](inp.md#inpconnectorsection) · [`ConstraintDefinition`](assembly.md#constraintdefinition) · [`ConstraintParameters`](assembly.md#constraintparameters) · [`Contact`](loads.md#contact) · [`ContactBase`](loads.md#contactbase) · [`ContactBaseDefinition`](loads.md#contactbasedefinition) · [`ContactBaseParameters`](loads.md#contactbaseparameters) · [`ContactDefinition`](loads.md#contactdefinition) · [`inp::ContactInclusions`](inp.md#inpcontactinclusions) · [`inp::ContactPair`](inp.md#inpcontactpair) · [`ContactParameters`](loads.md#contactparameters) · [`inp::ContactProperty`](inp.md#inpcontactproperty) · [`inp::ContactPropertyAssignment`](inp.md#inpcontactpropertyassignment) · [`ContactSelf`](loads.md#contactself) · [`ContactSelfDefinition`](loads.md#contactselfdefinition) · [`ContactSelfParameters`](loads.md#contactselfparameters) · [`CoordinateLayout`](assembly.md#coordinatelayout) · [`Couple`](assembly.md#couple) · [`CoupleDefinition`](assembly.md#coupledefinition) · [`CoupleParameters`](assembly.md#coupleparameters) · [`inp::Coupling`](inp.md#inpcoupling)

### D

[`inp::Density`](inp.md#inpdensity) · [`InvariantHyperelastic::Derivatives`](materials.md#invarianthyperelasticderivatives) · [`inp::DistributedForce`](inp.md#inpdistributedforce) · [`inp::DistributedLoad`](inp.md#inpdistributedload)

### E

[`inp::Elastic`](inp.md#inpelastic) · [`Element3D`](elements.md#element3d) · [`Element3DDefinition`](elements.md#element3ddefinition) · [`Element3DParameters`](elements.md#element3dparameters) · [`ElementDefinition`](elements.md#elementdefinition) · [`ElementDofs`](elements.md#elementdofs) · [`ElementEnergy`](materials.md#elementenergy) · [`ElementEnergyDefinition`](materials.md#elementenergydefinition) · [`ElementEnergyParameters`](materials.md#elementenergyparameters) · [`inp::ElementOutput`](inp.md#inpelementoutput) · [`ElementParameters`](elements.md#elementparameters) · [`inp::Elements`](inp.md#inpelements) · [`inp::ElementSet`](inp.md#inpelementset) · [`EmptyParameters`](core.md#emptyparameters) · [`EnergyProvider`](core.md#energyprovider)

### F

[`FEAController`](core.md#feacontroller) · [`inp::FeaInp`](inp.md#inpfeainp) · [`ForceAndTangent`](core.md#forceandtangent) · [`ForceContribution`](core.md#forcecontribution) · [`topology::FSkewPenalty`](materials.md#topologyfskewpenalty) · [`topology::FSkewPenaltyDefinition`](materials.md#topologyfskewpenaltydefinition) · [`topology::FSkewPenaltyParameters`](materials.md#topologyfskewpenaltyparameters)

### G

[`inp::GeneralContact`](inp.md#inpgeneralcontact) · [`Gent`](materials.md#gent) · [`GentDefinition`](materials.md#gentdefinition) · [`GentParameters`](materials.md#gentparameters)

### H

[`inp::Hyperelastic`](inp.md#inphyperelastic)

### I

[`inp::InpRecord`](inp.md#inpinprecord) · [`Instance`](assembly.md#instance) · [`inp::Instance`](inp.md#inpinstance) · [`InstanceDefinition`](assembly.md#instancedefinition) · [`InstanceParameters`](assembly.md#instanceparameters) · [`InvariantHyperelastic`](materials.md#invarianthyperelastic) · [`StaticImplicitSolver::IterationState`](solver.md#staticimplicitsolveriterationstate)

### K

[`inp::Kinematic`](inp.md#inpkinematic)

### L

[`inp::LabelSet`](inp.md#inplabelset) · [`LinearElastic`](materials.md#linearelastic) · [`LinearElasticDefinition`](materials.md#linearelasticdefinition) · [`LinearElasticParameters`](materials.md#linearelasticparameters) · [`LoadDefinition`](loads.md#loaddefinition) · [`LoadParameters`](loads.md#loadparameters) · [`LogLevel`](solver.md#loglevel)

### M

[`inp::Material`](inp.md#inpmaterial) · [`MaterialDefinition`](materials.md#materialdefinition) · [`MaterialParameters`](materials.md#materialparameters) · [`MaterialsBase`](materials.md#materialsbase) · [`inp::Mesh`](inp.md#inpmesh) · [`Moment`](loads.md#moment) · [`MomentDefinition`](loads.md#momentdefinition) · [`MomentParameters`](loads.md#momentparameters) · [`MooneyRivlin`](materials.md#mooneyrivlin) · [`MooneyRivlinDefinition`](materials.md#mooneyrivlindefinition) · [`MooneyRivlinParameters`](materials.md#mooneyrivlinparameters) · [`inp::MpcValue`](inp.md#inpmpcvalue) · [`inp::MultiPointConstraint`](inp.md#inpmultipointconstraint)

### N

[`inp::NamedBlock`](inp.md#inpnamedblock) · [`inp::NamedRecord`](inp.md#inpnamedrecord) · [`NeoHookean`](materials.md#neohookean) · [`NeoHookeanDefinition`](materials.md#neohookeandefinition) · [`NeoHookeanLnJ`](materials.md#neohookeanlnj) · [`NeoHookeanLnJDefinition`](materials.md#neohookeanlnjdefinition) · [`NeoHookeanLnJParameters`](materials.md#neohookeanlnjparameters) · [`NeoHookeanParameters`](materials.md#neohookeanparameters) · [`inp::NodalForce`](inp.md#inpnodalforce) · [`inp::NodeOutput`](inp.md#inpnodeoutput) · [`inp::Nodes`](inp.md#inpnodes) · [`inp::NodeSet`](inp.md#inpnodeset) · [`NumericalError`](solver.md#numericalerror)

### O

[`Ogden`](materials.md#ogden) · [`OgdenDefinition`](materials.md#ogdendefinition) · [`OgdenParameters`](materials.md#ogdenparameters) · [`inp::Orientation`](inp.md#inporientation) · [`inp::Output`](inp.md#inpoutput)

### P

[`Part`](part.md#part) · [`inp::Part`](inp.md#inppart) · [`PartDefinition`](part.md#partdefinition) · [`PartParameters`](part.md#partparameters) · [`PenaltyDof`](loads.md#penaltydof) · [`PenaltyDofDefinition`](loads.md#penaltydofdefinition) · [`PenaltyDofParameters`](loads.md#penaltydofparameters) · [`PenaltyJoint`](loads.md#penaltyjoint) · [`PenaltyJointDefinition`](loads.md#penaltyjointdefinition) · [`PenaltyJointParameters`](loads.md#penaltyjointparameters) · [`Pressure`](loads.md#pressure) · [`PressureDefinition`](loads.md#pressuredefinition) · [`PressureParameters`](loads.md#pressureparameters)

### Q

[`Q4`](part.md#q4) · [`Q4Definition`](part.md#q4definition) · [`Q4Parameters`](part.md#q4parameters) · [`Q8`](part.md#q8) · [`Q8Definition`](part.md#q8definition) · [`Q8Parameters`](part.md#q8parameters)

### R

[`inp::RawRecord`](inp.md#inprawrecord) · [`archive::Reader`](archive.md#archivereader) · [`archive::Record`](archive.md#archiverecord) · [`compat::Record`](archive.md#compatrecord) · [`inp::RecordList`](inp.md#inprecordlist) · [`ReferencePoint`](assembly.md#referencepoint) · [`ReferencePointDefinition`](assembly.md#referencepointdefinition) · [`ReferencePointParameters`](assembly.md#referencepointparameters) · [`Rotation`](assembly.md#rotation)

### S

[`ContactBase::Side`](loads.md#contactbaseside) · [`SingleDoFJoint`](loads.md#singledofjoint) · [`SingleDoFJointDefinition`](loads.md#singledofjointdefinition) · [`SingleDoFJointParameters`](loads.md#singledofjointparameters) · [`SolidQuadrature`](elements.md#solidquadrature) · [`inp::SolidSection`](inp.md#inpsolidsection) · [`SparseSolver`](solver.md#sparsesolver) · [`SphericalJoint`](loads.md#sphericaljoint) · [`SphericalJointDefinition`](loads.md#sphericaljointdefinition) · [`SphericalJointParameters`](loads.md#sphericaljointparameters) · [`inp::Spring`](inp.md#inpspring) · [`SpringRpPoint`](loads.md#springrppoint) · [`SpringRpPointDefinition`](loads.md#springrppointdefinition) · [`SpringRpPointParameters`](loads.md#springrppointparameters) · [`SpringRpRp`](loads.md#springrprp) · [`SpringRpRpDefinition`](loads.md#springrprpdefinition) · [`SpringRpRpParameters`](loads.md#springrprpparameters) · [`inp::Static`](inp.md#inpstatic) · [`StaticImplicitSolver`](solver.md#staticimplicitsolver) · [`StaticOptions`](solver.md#staticoptions) · [`StaticResult`](solver.md#staticresult) · [`StaticSensitivityAnalyzer`](solver.md#staticsensitivityanalyzer) · [`StaticSensitivityState`](solver.md#staticsensitivitystate) · [`TaskScheduler::Step`](solver.md#taskschedulerstep) · [`inp::Step`](inp.md#inpstep) · [`Surface`](part.md#surface) · [`inp::Surface`](inp.md#inpsurface) · [`inp::SurfaceBehavior`](inp.md#inpsurfacebehavior) · [`SurfaceDefinition`](part.md#surfacedefinition) · [`inp::SurfaceEntry`](inp.md#inpsurfaceentry) · [`SurfaceGroup`](part.md#surfacegroup) · [`inp::SurfaceInteraction`](inp.md#inpsurfaceinteraction) · [`inp::SurfaceLoad`](inp.md#inpsurfaceload) · [`SurfaceParameters`](part.md#surfaceparameters) · [`SurfaceQuadrature`](part.md#surfacequadrature) · [`System`](assembly.md#system)

### T

[`T3`](part.md#t3) · [`T3Definition`](part.md#t3definition) · [`T3Parameters`](part.md#t3parameters) · [`T6`](part.md#t6) · [`T6Definition`](part.md#t6definition) · [`T6Parameters`](part.md#t6parameters) · [`TaggedDefinition`](core.md#taggeddefinition) · [`TaskScheduler`](solver.md#taskscheduler)

### V

[`InvariantHyperelastic::Volume`](materials.md#invarianthyperelasticvolume)

### W

[`topology::WeightedMaterial`](materials.md#topologyweightedmaterial) · [`topology::WeightedMaterialDefinition`](materials.md#topologyweightedmaterialdefinition) · [`topology::WeightedMaterialParameters`](materials.md#topologyweightedmaterialparameters) · [`WorkCondition`](loads.md#workcondition) · [`archive::Writer`](archive.md#archivewriter)

### Y

[`Yeoh`](materials.md#yeoh) · [`YeohDefinition`](materials.md#yeohdefinition) · [`YeohParameters`](materials.md#yeohparameters)
