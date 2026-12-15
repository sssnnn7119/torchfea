# 材料、附加能量与拓扑优化 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/materials.md)

材料作用于变形梯度，附加能量可以直接依赖单元位移。加权材料以材料比例缩放响应，以物理密度计算体积分数。

| 职责                             | 类型                                                                                                                                                                                                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 三维材料的能量与本构接口         | [`MaterialsBase`](materials.md#materialsbase)                                                                                                                                                                                                                 |
| 材料                             | [`MaterialDefinition`](materials.md#materialdefinition) · [`MaterialParameters`](materials.md#materialparameters)                                                                                                                                             |
| 以修正不变量为输入的共同本构     | [`InvariantHyperelastic`](materials.md#invarianthyperelastic)                                                                                                                                                                                                 |
| 体积能形式                       | [`InvariantHyperelastic::Volume`](materials.md#invarianthyperelasticvolume)                                                                                                                                                                                   |
| 等容能及其对不变量的导数         | [`InvariantHyperelastic::Derivatives`](materials.md#invarianthyperelasticderivatives)                                                                                                                                                                         |
| 线弹性材料                       | [`LinearElastic`](materials.md#linearelastic) · [`LinearElasticDefinition`](materials.md#linearelasticdefinition) · [`LinearElasticParameters`](materials.md#linearelasticparameters)                                                                         |
| Neo-Hookean 材料                 | [`NeoHookean`](materials.md#neohookean) · [`NeoHookeanDefinition`](materials.md#neohookeandefinition) · [`NeoHookeanParameters`](materials.md#neohookeanparameters)                                                                                           |
| 对数体积项的 Neo-Hookean 材料    | [`NeoHookeanLnJ`](materials.md#neohookeanlnj) · [`NeoHookeanLnJDefinition`](materials.md#neohookeanlnjdefinition) · [`NeoHookeanLnJParameters`](materials.md#neohookeanlnjparameters)                                                                         |
| 双不变量 Mooney-Rivlin 材料      | [`MooneyRivlin`](materials.md#mooneyrivlin) · [`MooneyRivlinDefinition`](materials.md#mooneyrivlindefinition) · [`MooneyRivlinParameters`](materials.md#mooneyrivlinparameters)                                                                               |
| 第一修正不变量的三项多项式材料   | [`Yeoh`](materials.md#yeoh) · [`YeohDefinition`](materials.md#yeohdefinition) · [`YeohParameters`](materials.md#yeohparameters)                                                                                                                               |
| 有限伸长的 Gent 材料             | [`Gent`](materials.md#gent) · [`GentDefinition`](materials.md#gentdefinition) · [`GentParameters`](materials.md#gentparameters)                                                                                                                               |
| 八链网络材料                     | [`ArrudaBoyce`](materials.md#arrudaboyce) · [`ArrudaBoyceDefinition`](materials.md#arrudaboycedefinition) · [`ArrudaBoyceParameters`](materials.md#arrudaboyceparameters)                                                                                     |
| 主伸长形式的 Ogden 材料          | [`Ogden`](materials.md#ogden) · [`OgdenDefinition`](materials.md#ogdendefinition) · [`OgdenParameters`](materials.md#ogdenparameters)                                                                                                                         |
| 附加单元能量                     | [`ElementEnergy`](materials.md#elementenergy) · [`ElementEnergyDefinition`](materials.md#elementenergydefinition) · [`ElementEnergyParameters`](materials.md#elementenergyparameters)                                                                         |
| 按积分点比例缩放的基础材料       | [`topology::WeightedMaterial`](materials.md#topologyweightedmaterial) · [`topology::WeightedMaterialDefinition`](materials.md#topologyweightedmaterialdefinition) · [`topology::WeightedMaterialParameters`](materials.md#topologyweightedmaterialparameters) |
| 基于变形梯度反对称部分的附加能量 | [`topology::FSkewPenalty`](materials.md#topologyfskewpenalty) · [`topology::FSkewPenaltyDefinition`](materials.md#topologyfskewpenaltydefinition) · [`topology::FSkewPenaltyParameters`](materials.md#topologyfskewpenaltyparameters)                         |

## 类型与成员

### MaterialsBase

[C++ 声明](../../src/include/part/elements/materials/base.h#L55) · [Python 类型](../../python/torchfea/materials/base.pyi#L12) · 继承 [`Component`](core.md#component)

-   弱引用　`m_parent` → `BaseElement`
-   值成员　`m_region_name`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_parameters`、`get_definition`、`get_input_definition`、`get_parent`、`strain_energy_density_C3`、`material_Constitutive_C3`

| 方法与访问范围                                                                                   | 作用                                       |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------ |
| 受保护 · [`_field(p_value, p_reference)`](../../src/include/part/elements/materials/base.h#L107) | 将材料值广播到单元和积分点两个维度         |
| 受保护 · [`bind_parent(p_parent)`](../../src/include/part/elements/materials/base.h#L119)        | 保存指向父组件的弱引用，并按需连接下级组件 |
| 受保护 · [`_bind_child(p_child)`](../../src/include/part/elements/materials/base.h#L123)         | 将被包装的材料与所属单元和材料分区相连     |
| 受保护 · [`_get_region_name()`](../../src/include/part/elements/materials/base.h#L130)           | 读取本材料对应的分区名                     |

### MaterialDefinition

[C++ 声明](../../src/include/part/elements/materials/base.h#L23) · [Python 类型](../../python/torchfea/materials/base.pyi#L10) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   [通用方法](README.md#通用方法)　`create_component`、`deserialize`、`register_type`、`_registry`

### MaterialParameters

[C++ 声明](../../src/include/part/elements/materials/base.h#L17) · [Python 类型](../../python/torchfea/materials/base.pyi#L9) · 继承 [`ComponentParameters`](core.md#componentparameters)

材料参数基类。

### InvariantHyperelastic

[C++ 声明](../../src/include/part/elements/materials/invariant_hyperelastic.h#L8) · 继承 [`MaterialsBase`](materials.md#materialsbase)

-   值成员　`m_volume_type`、`m_second`
-   张量　`m_kappa`
-   [通用方法](README.md#通用方法)　`strain_energy_density_C3`、`material_Constitutive_C3`

| 方法与访问范围                                                                                                | 作用                             |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| [`get_kappa()`](../../src/include/part/elements/materials/invariant_hyperelastic.h#L29)                       | 读取体积模量的张量副本           |
| 受保护 · [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/invariant_hyperelastic.h#L51) | 计算等容能及其对修正不变量的导数 |

### InvariantHyperelastic::Volume

[C++ 声明](../../src/include/part/elements/materials/invariant_hyperelastic.h#L12)

-   枚举值　`quadratic`、`logarithmic`、`abaqus_arruda`

### InvariantHyperelastic::Derivatives

[C++ 声明](../../src/include/part/elements/materials/invariant_hyperelastic.h#L20)

-   张量　`m_energy`、`m_w1`、`m_w11`、`m_w2`

### LinearElastic

[C++ 声明](../../src/include/part/elements/materials/linear_elastic.h#L101) · [Python 类型](../../python/torchfea/materials/linear_elastic.pyi#L17) · 继承 [`MaterialsBase`](materials.md#materialsbase)

-   张量　`m_E`、`m_nu`
-   共享持有　`m_definition` → `LinearElasticDefinition`、`m_parameters` → `LinearElasticParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`strain_energy_density_C3`、`material_Constitutive_C3`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法与访问范围                                                                         | 作用                                   |
| -------------------------------------------------------------------------------------- | -------------------------------------- |
| [`get_E()`](../../src/include/part/elements/materials/linear_elastic.h#L109)           | 读取杨氏模量的张量副本                 |
| [`get_nu()`](../../src/include/part/elements/materials/linear_elastic.h#L112)          | 读取泊松比的张量副本                   |
| 私有 · [`_lame(p_F)`](../../src/include/part/elements/materials/linear_elastic.h#L166) | 由弹性参数得到第一 Lamé 常数和剪切模量 |

### LinearElasticDefinition

[C++ 声明](../../src/include/part/elements/materials/linear_elastic.h#L67) · [Python 类型](../../python/torchfea/materials/linear_elastic.pyi#L13) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`LinearElasticDefinition(p_parameters)`](../../src/include/part/elements/materials/linear_elastic.h#L81)
-   值成员　`m_parameters` → `LinearElasticParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### LinearElasticParameters

[C++ 声明](../../src/include/part/elements/materials/linear_elastic.h#L14) · [Python 类型](../../python/torchfea/materials/linear_elastic.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`LinearElasticParameters(p_E, p_nu)`](../../src/include/part/elements/materials/linear_elastic.h#L25)
-   张量　`m_E`、`m_nu`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### NeoHookean

[C++ 声明](../../src/include/part/elements/materials/neo_hookean.h#L99) · [Python 类型](../../python/torchfea/materials/neo_hookean.pyi#L17) · 继承 [`MaterialsBase`](materials.md#materialsbase)

-   张量　`m_mu`、`m_kappa`
-   共享持有　`m_definition` → `NeoHookeanDefinition`、`m_parameters` → `NeoHookeanParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`strain_energy_density_C3`、`material_Constitutive_C3`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                          | 作用                     |
| ----------------------------------------------------------------------------- | ------------------------ |
| [`get_mu()`](../../src/include/part/elements/materials/neo_hookean.h#L107)    | 读取材料参数 μ的张量副本 |
| [`get_kappa()`](../../src/include/part/elements/materials/neo_hookean.h#L110) | 读取体积模量的张量副本   |

### NeoHookeanDefinition

[C++ 声明](../../src/include/part/elements/materials/neo_hookean.h#L67) · [Python 类型](../../python/torchfea/materials/neo_hookean.pyi#L13) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`NeoHookeanDefinition(p_parameters)`](../../src/include/part/elements/materials/neo_hookean.h#L81)
-   值成员　`m_parameters` → `NeoHookeanParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### NeoHookeanParameters

[C++ 声明](../../src/include/part/elements/materials/neo_hookean.h#L14) · [Python 类型](../../python/torchfea/materials/neo_hookean.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`NeoHookeanParameters(p_mu, p_kappa)`](../../src/include/part/elements/materials/neo_hookean.h#L25)
-   张量　`m_mu`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### NeoHookeanLnJ

[C++ 声明](../../src/include/part/elements/materials/neo_hookean_lnj.h#L99) · [Python 类型](../../python/torchfea/materials/neo_hookean_lnj.pyi#L17) · 继承 [`InvariantHyperelastic`](materials.md#invarianthyperelastic)

-   张量　`m_mu`
-   共享持有　`m_definition` → `NeoHookeanLnJDefinition`、`m_parameters` → `NeoHookeanLnJParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                                           | 作用                             |
| ---------------------------------------------------------------------------------------------- | -------------------------------- |
| [`get_mu()`](../../src/include/part/elements/materials/neo_hookean_lnj.h#L107)                 | 读取材料参数 μ的张量副本         |
| [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/neo_hookean_lnj.h#L119) | 计算等容能及其对修正不变量的导数 |

### NeoHookeanLnJDefinition

[C++ 声明](../../src/include/part/elements/materials/neo_hookean_lnj.h#L65) · [Python 类型](../../python/torchfea/materials/neo_hookean_lnj.pyi#L13) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`NeoHookeanLnJDefinition(p_parameters)`](../../src/include/part/elements/materials/neo_hookean_lnj.h#L79)
-   值成员　`m_parameters` → `NeoHookeanLnJParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### NeoHookeanLnJParameters

[C++ 声明](../../src/include/part/elements/materials/neo_hookean_lnj.h#L13) · [Python 类型](../../python/torchfea/materials/neo_hookean_lnj.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`NeoHookeanLnJParameters(p_mu, p_kappa)`](../../src/include/part/elements/materials/neo_hookean_lnj.h#L23)
-   张量　`m_mu`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### MooneyRivlin

[C++ 声明](../../src/include/part/elements/materials/mooney_rivlin.h#L100) · [Python 类型](../../python/torchfea/materials/mooney_rivlin.pyi#L18) · 继承 [`InvariantHyperelastic`](materials.md#invarianthyperelastic)

-   张量　`m_c10`、`m_c01`
-   共享持有　`m_definition` → `MooneyRivlinDefinition`、`m_parameters` → `MooneyRivlinParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                                         | 作用                             |
| -------------------------------------------------------------------------------------------- | -------------------------------- |
| [`get_c10()`](../../src/include/part/elements/materials/mooney_rivlin.h#L108)                | 读取第一修正不变量系数的张量副本 |
| [`get_c01()`](../../src/include/part/elements/materials/mooney_rivlin.h#L111)                | 读取第二修正不变量系数的张量副本 |
| [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/mooney_rivlin.h#L123) | 计算等容能及其对修正不变量的导数 |

### MooneyRivlinDefinition

[C++ 声明](../../src/include/part/elements/materials/mooney_rivlin.h#L68) · [Python 类型](../../python/torchfea/materials/mooney_rivlin.pyi#L14) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`MooneyRivlinDefinition(p_parameters)`](../../src/include/part/elements/materials/mooney_rivlin.h#L82)
-   值成员　`m_parameters` → `MooneyRivlinParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### MooneyRivlinParameters

[C++ 声明](../../src/include/part/elements/materials/mooney_rivlin.h#L13) · [Python 类型](../../python/torchfea/materials/mooney_rivlin.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`MooneyRivlinParameters(p_c10, p_c01, p_kappa)`](../../src/include/part/elements/materials/mooney_rivlin.h#L25)
-   张量　`m_c10`、`m_c01`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### Yeoh

[C++ 声明](../../src/include/part/elements/materials/yeoh.h#L104) · [Python 类型](../../python/torchfea/materials/yeoh.pyi#L21) · 继承 [`InvariantHyperelastic`](materials.md#invarianthyperelastic)

-   张量　`m_c1`、`m_c2`、`m_c3`
-   共享持有　`m_definition` → `YeohDefinition`、`m_parameters` → `YeohParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                                | 作用                             |
| ----------------------------------------------------------------------------------- | -------------------------------- |
| [`get_c1()`](../../src/include/part/elements/materials/yeoh.h#L112)                 | 读取一次项系数的张量副本         |
| [`get_c2()`](../../src/include/part/elements/materials/yeoh.h#L115)                 | 读取二次项系数的张量副本         |
| [`get_c3()`](../../src/include/part/elements/materials/yeoh.h#L118)                 | 读取三次项系数的张量副本         |
| [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/yeoh.h#L130) | 计算等容能及其对修正不变量的导数 |

### YeohDefinition

[C++ 声明](../../src/include/part/elements/materials/yeoh.h#L72) · [Python 类型](../../python/torchfea/materials/yeoh.pyi#L17) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`YeohDefinition(p_parameters)`](../../src/include/part/elements/materials/yeoh.h#L86)
-   值成员　`m_parameters` → `YeohParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### YeohParameters

[C++ 声明](../../src/include/part/elements/materials/yeoh.h#L13) · [Python 类型](../../python/torchfea/materials/yeoh.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`YeohParameters(p_c1, p_c2, p_c3, p_kappa)`](../../src/include/part/elements/materials/yeoh.h#L27)
-   张量　`m_c1`、`m_c2`、`m_c3`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### Gent

[C++ 声明](../../src/include/part/elements/materials/gent.h#L99) · [Python 类型](../../python/torchfea/materials/gent.pyi#L18) · 继承 [`InvariantHyperelastic`](materials.md#invarianthyperelastic)

-   张量　`m_mu`、`m_Jm`
-   共享持有　`m_definition` → `GentDefinition`、`m_parameters` → `GentParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                                | 作用                             |
| ----------------------------------------------------------------------------------- | -------------------------------- |
| [`get_mu()`](../../src/include/part/elements/materials/gent.h#L107)                 | 读取材料参数 μ的张量副本         |
| [`get_Jm()`](../../src/include/part/elements/materials/gent.h#L110)                 | 读取锁定参数 Jm的张量副本        |
| [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/gent.h#L122) | 计算等容能及其对修正不变量的导数 |

### GentDefinition

[C++ 声明](../../src/include/part/elements/materials/gent.h#L67) · [Python 类型](../../python/torchfea/materials/gent.pyi#L14) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`GentDefinition(p_parameters)`](../../src/include/part/elements/materials/gent.h#L81)
-   值成员　`m_parameters` → `GentParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### GentParameters

[C++ 声明](../../src/include/part/elements/materials/gent.h#L13) · [Python 类型](../../python/torchfea/materials/gent.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`GentParameters(p_mu, p_Jm, p_kappa)`](../../src/include/part/elements/materials/gent.h#L25)
-   张量　`m_mu`、`m_Jm`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### ArrudaBoyce

[C++ 声明](../../src/include/part/elements/materials/arruda_boyce.h#L106) · [Python 类型](../../python/torchfea/materials/arruda_boyce.pyi#L21) · 继承 [`InvariantHyperelastic`](materials.md#invarianthyperelastic)

-   张量　`m_mu`、`m_N`
-   共享持有　`m_definition` → `ArrudaBoyceDefinition`、`m_parameters` → `ArrudaBoyceParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                                        | 作用                             |
| ------------------------------------------------------------------------------------------- | -------------------------------- |
| [`get_mu()`](../../src/include/part/elements/materials/arruda_boyce.h#L114)                 | 读取材料参数 μ的张量副本         |
| [`get_N()`](../../src/include/part/elements/materials/arruda_boyce.h#L117)                  | 读取链段数 N的张量副本           |
| [`_derivatives(p_I1, p_I2)`](../../src/include/part/elements/materials/arruda_boyce.h#L129) | 计算等容能及其对修正不变量的导数 |

### ArrudaBoyceDefinition

[C++ 声明](../../src/include/part/elements/materials/arruda_boyce.h#L68) · [Python 类型](../../python/torchfea/materials/arruda_boyce.pyi#L14) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`ArrudaBoyceDefinition(p_parameters, p_abaqus_volume)`](../../src/include/part/elements/materials/arruda_boyce.h#L85)
-   值成员　`m_parameters` → `ArrudaBoyceParameters`、`m_abaqus_volume`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### ArrudaBoyceParameters

[C++ 声明](../../src/include/part/elements/materials/arruda_boyce.h#L13) · [Python 类型](../../python/torchfea/materials/arruda_boyce.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`ArrudaBoyceParameters(p_mu, p_N, p_kappa)`](../../src/include/part/elements/materials/arruda_boyce.h#L25)
-   张量　`m_mu`、`m_N`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### Ogden

[C++ 声明](../../src/include/part/elements/materials/ogden.h#L100) · [Python 类型](../../python/torchfea/materials/ogden.pyi#L20) · 继承 [`MaterialsBase`](materials.md#materialsbase)

-   张量　`m_mu`、`m_alpha`、`m_kappa`
-   共享持有　`m_definition` → `OgdenDefinition`、`m_parameters` → `OgdenParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`strain_energy_density_C3`、`material_Constitutive_C3`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法                                                                    | 作用                     |
| ----------------------------------------------------------------------- | ------------------------ |
| [`get_mu()`](../../src/include/part/elements/materials/ogden.h#L108)    | 读取材料参数 μ的张量副本 |
| [`get_alpha()`](../../src/include/part/elements/materials/ogden.h#L111) | 读取Ogden 指数的张量副本 |
| [`get_kappa()`](../../src/include/part/elements/materials/ogden.h#L114) | 读取体积模量的张量副本   |

### OgdenDefinition

[C++ 声明](../../src/include/part/elements/materials/ogden.h#L68) · [Python 类型](../../python/torchfea/materials/ogden.pyi#L16) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`OgdenDefinition(p_parameters)`](../../src/include/part/elements/materials/ogden.h#L82)
-   值成员　`m_parameters` → `OgdenParameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### OgdenParameters

[C++ 声明](../../src/include/part/elements/materials/ogden.h#L13) · [Python 类型](../../python/torchfea/materials/ogden.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`OgdenParameters(p_mu, p_alpha, p_kappa)`](../../src/include/part/elements/materials/ogden.h#L25)
-   张量　`m_mu`、`m_alpha`、`m_kappa`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### ElementEnergy

[C++ 声明](../../src/include/part/elements/dimension3/element_energy.h#L52) · [Python 类型](../../python/torchfea/elements/dimension3/element_energy.pyi#L12) · 继承 [`Component`](core.md#component)

-   弱引用　`m_parent` → `Element3D`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`set_parameters`、`get_input_definition`、`get_potential_energy`、`get_force_and_tangent`、`prepare`、`get_parent`

### ElementEnergyDefinition

[C++ 声明](../../src/include/part/elements/dimension3/element_energy.h#L23) · [Python 类型](../../python/torchfea/elements/dimension3/element_energy.pyi#L10) · 继承 [`TaggedDefinition`](core.md#taggeddefinition)

-   [通用方法](README.md#通用方法)　`create_component`、`deserialize`、`register_type`、`_registry`

### ElementEnergyParameters

[C++ 声明](../../src/include/part/elements/dimension3/element_energy.h#L17) · [Python 类型](../../python/torchfea/elements/dimension3/element_energy.pyi#L9) · 继承 [`ComponentParameters`](core.md#componentparameters)

附加能量参数基类。

### topology::WeightedMaterial

[C++ 声明](../../modules/topology/weighted_material.h#L98) · [Python 类型](../../python/torchfea/topology/weighted_material.pyi#L21) · 继承 [`MaterialsBase`](materials.md#materialsbase)

-   共享持有　`m_definition` → `WeightedMaterialDefinition`、`m_parameters` → `WeightedMaterialParameters`、`m_material` → `MaterialsBase`
-   张量　`m_material_ratio`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`prepare`、`strain_energy_density_C3`、`material_Constitutive_C3`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`

| 方法与访问范围                                                                      | 作用                                       |
| ----------------------------------------------------------------------------------- | ------------------------------------------ |
| [`get_material_ratio()`](../../modules/topology/weighted_material.h#L127)           | 返回准备后的积分点材料比例                 |
| [`get_material()`](../../modules/topology/weighted_material.h#L155)                 | 访问内部基础材料                           |
| [`get_volume_fraction(p_density)`](../../modules/topology/weighted_material.h#L162) | 按参考体积权重对传入的物理密度求平均       |
| 私有 · [`bind_parent(p_parent)`](../../modules/topology/weighted_material.h#L178)   | 保存指向父组件的弱引用，并按需连接下级组件 |

### topology::WeightedMaterialDefinition

[C++ 声明](../../modules/topology/weighted_material.h#L52) · [Python 类型](../../python/torchfea/topology/weighted_material.pyi#L14) · 继承 [`MaterialDefinition`](materials.md#materialdefinition)

-   构造　[`WeightedMaterialDefinition(p_material, p_parameters)`](../../modules/topology/weighted_material.h#L70)（按值传入材料定义）、[`WeightedMaterialDefinition(p_material, p_parameters)`](../../modules/topology/weighted_material.h#L77)（传入材料定义的共享指针）
-   共享持有　`m_material_def` → `MaterialDefinition`
-   值成员　`m_parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### topology::WeightedMaterialParameters

[C++ 声明](../../modules/topology/weighted_material.h#L10) · [Python 类型](../../python/torchfea/topology/weighted_material.pyi#L8) · 继承 [`MaterialParameters`](materials.md#materialparameters)

-   构造　[`WeightedMaterialParameters(p_material_ratio)`](../../modules/topology/weighted_material.h#L17)
-   张量　`m_material_ratio`
-   [通用方法](README.md#通用方法)　`detached`、`clone`

### topology::FSkewPenalty

[C++ 声明](../../modules/topology/fskew_penalty.h#L77) · [Python 类型](../../python/torchfea/topology/fskew_penalty.pyi#L18) · 继承 [`ElementEnergy`](materials.md#elementenergy)

-   张量　`m_penalty_factor`、`m_weighted_factor`、`m_hessians`
-   共享持有　`m_definition` → `FSkewPenaltyDefinition`、`m_parameters` → `FSkewPenaltyParameters`
-   [通用方法](README.md#通用方法)　`shallow_copy`、`get_definition`、`get_input_definition`、`get_parameters`、`set_parameters`、`get_potential_energy`、`get_force_and_tangent`、`prepare`

| 方法与访问范围                                                        | 作用                         |
| --------------------------------------------------------------------- | ---------------------------- |
| [`get_penalty_factor()`](../../modules/topology/fskew_penalty.h#L119) | 读取附加能量系数             |
| 私有 · [`_skew(p_u)`](../../modules/topology/fskew_penalty.h#L152)    | 计算附加能量使用的反对称部分 |

### topology::FSkewPenaltyDefinition

[C++ 声明](../../modules/topology/fskew_penalty.h#L49) · [Python 类型](../../python/torchfea/topology/fskew_penalty.pyi#L14) · 继承 [`ElementEnergyDefinition`](materials.md#elementenergydefinition)

-   构造　[`FSkewPenaltyDefinition(p_parameters)`](../../modules/topology/fskew_penalty.h#L61)
-   值成员　`m_parameters`
-   [通用方法](README.md#通用方法)　`create_component`、`write_fields`、`read_fields`、`get_type`

### topology::FSkewPenaltyParameters

[C++ 声明](../../modules/topology/fskew_penalty.h#L10) · [Python 类型](../../python/torchfea/topology/fskew_penalty.pyi#L8) · 继承 [`ElementEnergyParameters`](materials.md#elementenergyparameters)

-   构造　[`FSkewPenaltyParameters(p_penalty_factor)`](../../modules/topology/fskew_penalty.h#L17)
-   张量　`m_penalty_factor`
-   [通用方法](README.md#通用方法)　`detached`、`clone`
