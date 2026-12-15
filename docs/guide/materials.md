# 材料本构、附加能量与拓扑优化

[说明书目录](../README.md) · [整体流程](workflow.md) · [零件与单元](part.md) · [求解](solver.md) · [灵敏度](sensitivity.md) · [类与方法](../reference/materials.md)

一个实体单元块可以同时承载多种材料和多个附加能量项。**材料**在积分点接收变形梯度，给出能量密度、第一 Piola–Kirchhoff 应力和本构切线。**附加能量项**直接接收单元节点位移，给出已经积分的能量、节点力和切线块。两条路径在 `Element3D` 汇合。

| 计算内容                       | 调用入口                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------ |
| 指定变形下的单一材料响应       | `material.strain_energy_density_C3(F)`、`material.material_Constitutive_C3(F)` |
| 单元块各积分点的材料应力       | `block.get_first_piola_stress(u)`，自动处理分区与材料叠加                      |
| 材料与附加项的总能量、力和切线 | `block.get_potential_energy(u)`、`block.get_force_and_tangent(u)`              |
| 密度对刚度和体积分数的影响     | `WeightedMaterial` 的 `set_parameters()`、`get_volume_fraction(density)`       |
| 低密度区的稳定化贡献           | `block.get_energy(name)` 取得 `FSkewPenalty`，传入按单元整理的位移             |

## 继承关系与持有关系

下图是 C++ 本体的继承关系。Python 直接暴露具体材料和 `MaterialsBase`。

```mermaid
classDiagram
    Component <|-- MaterialsBase
    Component <|-- ElementEnergy
    MaterialsBase <|-- LinearElastic
    MaterialsBase <|-- NeoHookean
    MaterialsBase <|-- Ogden
    MaterialsBase <|-- InvariantHyperelastic
    InvariantHyperelastic <|-- NeoHookeanLnJ
    InvariantHyperelastic <|-- MooneyRivlin
    InvariantHyperelastic <|-- Yeoh
    InvariantHyperelastic <|-- Gent
    InvariantHyperelastic <|-- ArrudaBoyce
    MaterialsBase <|-- WeightedMaterial
    ElementEnergy <|-- FSkewPenalty
```

-   **定义**　材料定义继承 `MaterialDefinition`，附加项定义继承 `ElementEnergyDefinition`。二者都继承 `TaggedDefinition`。`serialize()` 写入类型名，具体定义的 `write_fields()` 保存参数。读取时，定义基类的 `deserialize()` 按标签调用对应的 `read_fields()`。`WeightedMaterialDefinition` 另持有被包装材料的完整定义。
-   **参数**。材料的 `XxxParameters` 继承 `MaterialParameters`，附加项参数继承 `ElementEnergyParameters`，共同基类是 `ComponentParameters`。字段均为张量。`clone()` 保存计算图并独立分配 CPU 存储，`detached()` 用于从定义提取初始值。
-   **本体**。每个 `Element3D` 按名称持有 `shared_ptr<MaterialsBase>` 和 `shared_ptr<ElementEnergy>`。材料通过弱引用回查 `BaseElement`，附加项通过弱引用回查 `Element3D`。各本体保留只读定义与当前工作参数。两个块使用同一个材料定义时，分别创建材料本体，工作参数可以独立设置。
-   **组合材料**。`WeightedMaterial` 持有基础材料本体。`get_material()` 借用该本体。内核中的 `bind_parent()` 与 `_bind_child()` 把所属单元及分区名传给基础材料，因此它与外层材料作用于同一组单元行。

## 单元块的材料登记与查询

以一个有两行单元的块为例，下面将基体分配到整块，再对第 1 行叠加补强材料。所有行号从 0 开始。

```python
import torchfea as fe

matrix = fe.NeoHookeanDefinition(fe.NeoHookeanParameters(0.45, 4.5))
patch = fe.LinearElasticDefinition(fe.LinearElasticParameters(2.0, 0.25))
block_def = fe.C3D4Definition([[0, 1, 2, 3], [0, 2, 1, 4]])
block_def.add_material(matrix, "matrix")
block_def.add_material(patch, "patch", element_indices=[1])
assert block_def.material_element_indices["patch"].tolist() == [1]
```

| 位置                                                                           | 方法                                                                | 行为                                                                                                |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| [ElementDefinition](../../src/include/part/elements/base.h)                    | `add_material(definition, name, element_indices)`                   | 返回登记名称。省略行号表示整个块。显式行号会排序并去重。构造块时直接传入的材料默认名为 `material_0` |
| 同上                                                                           | `get_materials()`、`get_material_element_indices()`                 | C++ 返回材料定义表与受限材料的行号表。Python 对应 `materials` 和 `material_element_indices`         |
| [Python 单元定义](../../python/torchfea/elements/base.py)                      | `get_material(name)`、`set_materials(...)`、`delete_material(name)` | 按名读取、增改或删除。传入完整字典会替换材料表并清空原分区。删除时省略名称会清空所有材料及分区      |
| [Element3DDefinition](../../src/include/part/elements/dimension3/element_3d.h) | `add_energy`、`get_energy`、`get_energies`、`delete_energy`         | 管理独立的附加能量定义表。Python 用 `energies` 读全表                                               |
| `Element3D`                                                                    | `get_material(name)`、`get_energy(name)`                            | 取得工作本体。只有一种材料时可省略材料名。Python 也可通过 `block.materials`、`block.energies` 枚举  |
| 具体材料或能量项                                                               | `get_definition()`、`get_parameters()`、`set_parameters(record)`    | 分别读取定义、取得工作参数副本、替换工作参数。Python 的 `parameters` 属性支持整条记录读写           |
| C++ 材料和附加能量                                                             | `get_input_definition()`                                            | 用当前参数构造计算结果哈希所需的定义。加权材料递归处理基础材料                                      |

**覆盖与叠加**。登记了材料的块要求每行至少被一种材料覆盖。多个分区重叠时，同一行的能量密度、应力与切线分别相加。互斥分区各自指定独立的行号集合。附加能量对整块各计算一次。也可以只登记附加能量，此时材料能量密度和应力查询返回零。

**准备与更新**。重新分区或增删材料时编辑定义并重新初始化。只调整连续参数时，在本体上调用 `set_parameters()`。下一次求解会使用新输入。手动查询本构响应前先调用 `assembly.prepare()`，它会准备材料系数、积分几何和附加项。C++ 的 `shallow_copy(device)` 保留具体类型和工作参数，按设备共享或迁移张量，组合材料还会递归处理基础材料。

## 本构接口与参数形状

令 `E` 为块内单元数，`R` 为某个材料实际覆盖的行数，`Q` 为每个单元的积分点数。整块位移查询由 [Element3D](part.md) 处理。直接调用 [MaterialsBase](../../src/include/part/elements/materials/base.h) 时，输入已按分区顺序取出的变形梯度 `F[R,Q,3,3]`。

| 接口                                 | 输入与输出                                                                                                           |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| `strain_energy_density_C3(F)`        | 每单位参考体积的应变能密度 `W[R,Q]`                                                                                  |
| `material_Constitutive_C3(F, true)`  | 一对张量，第一 Piola 应力 `P[R,Q,3,3]` 与一致切线 `D[R,Q,3,3,3,3]`。其中 `D[i,J,k,L]` 是 `P[i,J]` 对 `F[k,L]` 的偏导 |
| `material_Constitutive_C3(F, false)` | 只计算应力。返回值第二项在 C++ 为 `torch::Tensor{}`，在 Python 为 `None`。Python 的 `tangent` 默认为 `True`          |

材料参数可用浮点标量表示均匀材料。普通空间变化系数建议显式写成 `[R,1]`、`[1,Q]` 或 `[R,Q]`，分别表示逐单元、逐积分点或全部点各自指定。受限区域按排序后的材料行顺序排列。`MaterialsBase::_field()` 对一维向量优先匹配积分点数，`LinearElastic` 与 `NeoHookean` 直接采用张量广播。行数与积分点数相同时，两个显式轴区分逐单元系数和逐积分点系数。Ogden 的项系数和拓扑模块的全块字段另有约定。

### 分区材料的应力叠加

接续前面的两行四面体，用均匀拉伸产生变形梯度，分别查询基体与补强材料的应力。补强材料只计算它所在的第 1 行，共一个积分点。把这行的应力加到基体上，应当与单元块直接返回的结果相同。

```python
import torch

nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
mesh = fe.PartDefinition(fe.PartParameters(nodes))
mesh.add_element(block_def, "solid")
controller = fe.FEAController()
controller.definition.add_part(mesh, "P")
controller.definition.add_instance(fe.InstanceDefinition("P"), "body")
assembly = controller.initialize()
assembly.prepare()
part = assembly.get_part("P")
block = part.get_element("solid")

u = part.get_reference_nodes() * 0.02
F = block.get_deformation_gradient(u)
P, D = block.get_material("matrix").material_Constitutive_C3(F)
extra, _ = block.get_material("patch").material_Constitutive_C3(F[1:], tangent=False)
assert D.shape == (2, 1, 3, 3, 3, 3)
expected = torch.cat([P[:1], P[1:] + extra])
torch.testing.assert_close(block.get_first_piola_stress(u), expected)
```

## 八种内置材料

参数列按 Python 构造顺序书写。例如构造 Neo-Hookean 材料定义时使用 `fe.NeoHookeanDefinition(fe.NeoHookeanParameters(mu, kappa))`。C++ 参数字段带 `m_` 前缀，例如 `m_mu`。准备后 C++ 使用 `get_mu()` 读取计算系数，Python 使用 `material.mu`。下表中其他字段也按同名规则访问，大小写与源码一致。

记 `J = det(F)`，`C = FᵀF`，`C̄ = J^(-2/3) C`。令 `x` 为 `C̄` 第一不变量减 3，`y` 为第二不变量减 3。超弹性材料的能量由等体积项与体积项相加。默认体积项为 `κ(J−1)²/2`，表中注明另外两种形式。涉及分数幂和对数的计算要求 `J > 0`。

| 本体                                                                          | 参数                | 计算内容与选择依据                                                                                                                 |
| ----------------------------------------------------------------------------- | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| [LinearElastic](../../src/kernel/part/elements/materials/linear_elastic.cpp)  | `E, nu`             | 杨氏模量与泊松比。用二者计算 Lamé 常数，对 Green–Lagrange 应变 `(C−I)/2` 使用二次能量，以 `F` 乘第二 Piola 应力得到第一 Piola 应力 |
| [NeoHookean](../../src/kernel/part/elements/materials/neo_hookean.cpp)        | `mu, kappa`         | 剪切模量与体积模量。等体积项为 `μx/2`，采用默认体积项                                                                              |
| [NeoHookeanLnJ](../../src/kernel/part/elements/materials/neo_hookean_lnj.cpp) | `mu, kappa`         | 等体积项同上，体积项为 `κ(ln J)²/2`。压缩量大时与上一种形式差异明显                                                                |
| [MooneyRivlin](../../src/kernel/part/elements/materials/mooney_rivlin.cpp)    | `c10, c01, kappa`   | 等体积项为 `c10 x + c01 y`，同时使用两个修正不变量                                                                                 |
| [Yeoh](../../src/kernel/part/elements/materials/yeoh.cpp)                     | `c1, c2, c3, kappa` | 等体积项为 `c1 x + c2 x² + c3 x³`                                                                                                  |
| [Gent](../../src/kernel/part/elements/materials/gent.cpp)                     | `mu, Jm, kappa`     | 等体积项为 `−μ Jm ln(1−x/Jm)/2`。检查极限伸长参数，使对数自变量为正                                                                |
| [ArrudaBoyce](../../src/kernel/part/elements/materials/arruda_boyce.cpp)      | `mu, N, kappa`      | 八链模型，按修正第一不变量展开至五次，`N` 为链段数。定义参数 `abaqus_volume=True` 时体积项为 `κ[(J²−1)/2−ln J]/2`                  |
| [Ogden](../../src/kernel/part/elements/materials/ogden.cpp)                   | `mu, alpha, kappa`  | 对各项的等体积主伸长幂求和，每项系数为 `2μ/α²`。`mu`、`alpha` 均为标量或一维同项数序列，项数至少为一，各指数满足 `α ≠ 0`           |

[InvariantHyperelastic](../../src/include/part/elements/materials/invariant_hyperelastic.h) 统一计算修正不变量、体积项及其对 `F` 的导数。派生类通过 `_derivatives(I1, I2)` 返回 `Derivatives`，包含等体积能量、第一不变量的一阶导数和按需计算的二阶导数，以及第二不变量的常数导数。`Volume` 枚举在 `quadratic`、`logarithmic` 和 `abaqus_arruda` 之间选择，`get_kappa()` 从该基类读取体积模量。

## 附加能量项

[ElementEnergy](../../src/include/part/elements/dimension3/element_energy.h) 通过 `get_parent()` 访问所属实体单元。其 `prepare()` 在几何积分数据准备后执行。令 `A` 为单元节点数。这里的输入 `u_local` 为 `[E,A,3]`，即每个单元按连接表取出的位移。若已有整个零件的局部位移 `u[N,3]`，Python 可用 `u[block.definition.elems]` 得到它。

| 方法                                      | 返回值                                          | 在总响应中的位置                                                                |
| ----------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------- |
| `get_potential_energy(u_local)`           | 标量                                            | 加到块的材料能量积分上                                                          |
| `get_force_and_tangent(u_local, tangent)` | 局部力 `[E,A,3]` 和可选的局部切线 `[E,A,A,3,3]` | 与材料的局部贡献相加后，统一散布到零件自由度。关闭切线时 Python 第二项为 `None` |

## 拓扑优化组件

构建选项 `TORCHFEA_ENABLE_TOPOLOGY` 默认开启。C++ 内核应用链接 [torchfea_topology](../../modules/topology/CMakeLists.txt)，类型位于 `torchfea::topology`。Python 可直接使用 `torchfea.WeightedMaterial` 和 `torchfea.FSkewPenalty`。设计变量、滤波、投影与惩罚插值由调用方确定，内核接收最终字段。

### WeightedMaterial

[WeightedMaterial](../../modules/topology/weighted_material.cpp) 把基础材料返回的能量密度、第一 Piola 应力和一致切线分别乘以材料比例。给定物理密度 `ρ`，可以由调用方选用 `r = r_min + (1−r_min)ρ³`，再将 `r` 写入 `WeightedMaterialParameters(material_ratio)`。

-   `prepare()` 先准备基础材料，再把比例展开至整个块的积分点，随后按分区提取。输入是 `[0,1]` 内的浮点标量、`[E,1]` 或 `[E,Q]`。分区至少包含一个积分点。
-   `get_parameters().material_ratio` 在 Python 中读取原始全块输入。`get_material_ratio()` 或 `material_ratio` 读取准备后的有效比例 `[R,Q]`。`get_material()` 可继续读取或修改基础材料参数。
-   `get_volume_fraction(density)` 接收与比例相同形状约定的全块物理密度，返回本分区的 `sum(ρ w) / sum(w)`，其中 `w` 是参考体积权重。若使用了惩罚插值，体积分数仍传入插值前的物理密度。

### FSkewPenalty

[FSkewPenalty](../../modules/topology/fskew_penalty.cpp) 用位移二阶导数组合约束低密度区的局部变形。`FSkewPenaltyParameters(penalty_factor)` 接收浮点标量、`[E,1]` 或 `[E,Q]`，系数取有限值且满足 `γ ≥ 0`。系数作用于整块，可将指定区域以外的值设为零。

`prepare()` 缓存物理坐标下形函数的 Hessian 及系数与积分权重的乘积。`get_penalty_factor()` 或 Python 的 `penalty_factor` 返回展开后的 `[E,Q]`。设 `G[k,i,j]` 是第 `k` 个位移分量对 `Xᵢ` 和 `Xⱼ` 的二阶导数。该项把 `G[k,i,j] − G[i,k,j]` 的平方和乘以系数和体积权重，再对所有积分点求和。`get_force_and_tangent()` 返回这个标量能量的一阶和二阶导数。

一次四面体 C3D4 的形函数二阶导数为零，此项在该单元上恒为零。若需在四面体上使用此项，可以将零件升阶为 C3D10，并按升阶后的积分点数提供字段。

### 密度场与材料比例、稳定化系数

下面用一个 C3D8 单元演示材料比例、稳定化和体积分数的区别。例子选用三次幂、最小比例 `1e-4` 和系数 `0.2`。用一个节点的试位移检查稳定化能量，体积分数仍等于物理密度。

```python
import torch
import torchfea as fe


def fields(rho):
    ratio = 1e-4 + (1 - 1e-4) * rho.pow(3)
    penalty = 0.2 * (1 - rho).square()
    return fe.WeightedMaterialParameters(ratio), fe.FSkewPenaltyParameters(penalty)


rho = torch.tensor([[0.6]], dtype=torch.float64)
ratio, penalty = fields(rho)
base = fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.3))
block_def = fe.C3D8Definition([list(range(8))])
block_def.add_material(fe.WeightedMaterialDefinition(base, ratio), "matrix")
block_def.add_energy(fe.FSkewPenaltyDefinition(penalty), "void")
nodes = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
mesh = fe.PartDefinition(fe.PartParameters(nodes))
mesh.add_element(block_def, "body")
controller = fe.FEAController()
controller.definition.add_part(mesh, "cube")
controller.definition.add_instance(fe.InstanceDefinition("cube"), "i")
assembly = controller.initialize()
assembly.prepare()
block = assembly.get_part("cube").get_element("body")
matrix = block.get_material("matrix")
void = block.get_energy("void")
torch.testing.assert_close(matrix.get_volume_fraction(rho), rho.squeeze())
assert matrix.get_material_ratio().shape == (1, 8)

u = torch.zeros(8, 3, dtype=torch.float64)
u[6, 0] = 0.01
u_local = u[block.definition.elems]
stabilization = void.get_potential_energy(u_local)
elastic = (block.get_strain_energy_density(u) * block.get_weights()).sum()
assert stabilization.item() > 0
torch.testing.assert_close(block.get_potential_energy(u), elastic + stabilization)
```

数值求解和[灵敏度分析](sensitivity.md)共用下列映射。求解前调用 `apply_design(controller.definition, rho)` 并重新初始化。求导时分析器在定义副本上执行同一映射，重建计算图。

```python
def apply_design(definition, rho):
    block = definition.get_part("cube").get_element("body")
    ratio, penalty = fields(rho)
    block.get_material("matrix").parameters = ratio
    block.get_energy("void").parameters = penalty
```

保存模型时，`.tfea` 记录定义树中的比例、基础材料和附加项。保存更新后的设计前，先同步相应的定义参数。INP 导出器遇到这两类扩展时会报错。带边界、压力载荷与灵敏度的完整算例见 [Python 回归测试](../../modules/topology/tests/test_topology_bindings.py)和 [C++ 拓扑算例](../../modules/topology/example/topology_test.cpp)。
