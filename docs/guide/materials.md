# 材料本构、附加能量与拓扑优化

[说明书目录](../README.md) · [整体流程](workflow.md) · [零件与单元](part.md) · [求解](solver.md) · [灵敏度](sensitivity.md) · [类与方法](../reference/materials.md) · [拓扑优化模块设计](../design/topology.md)

一个实体单元块可包含多种材料和多个附加能量项。**材料**根据积分点的变形梯度计算应变能密度、第一 Piola–Kirchhoff 应力和本构切线。**附加能量项**根据单元节点位移计算积分后的能量、节点力和切线刚度矩阵。`Element3D` 分别累加各项的能量、力和切线刚度贡献。

| 计算内容                       | 调用入口                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------ |
| 指定变形下的单一材料响应       | `material.strain_energy_density_C3(F)`、`material.material_Constitutive_C3(F)` |
| 单元块各积分点的材料应力       | `block.get_first_piola_stress(u)`，自动处理分区与材料叠加                      |
| 材料与附加项的总能量、力和切线 | `block.get_potential_energy(u)`、`block.get_force_and_tangent(u)`              |
| 密度对刚度和体积分数的影响     | `WeightedMaterialDefinition.parameters` 与 `get_volume_fraction(density)`      |
| 低密度区的稳定化贡献           | `block.get_energy(name)` 取得 `FSkewPenalty`，传入按单元整理的位移             |

## 继承关系与持有关系

下图展示 C++ 组件的继承关系。Python 提供各具体材料和公共基类 `MaterialsBase`。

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

单元块按名称持有材料和附加能量。每种材料的定义、参数与本体分别继承 `MaterialDefinition`、`MaterialParameters` 和 `MaterialsBase`。附加能量对应 `ElementEnergyDefinition`、`ElementEnergyParameters` 和 `ElementEnergy`。材料和能量项通过弱引用访问所属单元。多个块可以使用同一份源材料定义，各自持有计算缓存。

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
| [Python 单元定义](../../python/torchfea/elements/base.py)                      | `get_material(name)`、`set_materials(...)`、`delete_material(name)` | 按名称读取、增改或删除。传入完整字典会替换材料表并清空原分区。删除时省略名称会清空所有材料及分区    |
| [Element3DDefinition](../../src/include/part/elements/dimension3/element_3d.h) | `add_energy`、`get_energy`、`get_energies`、`delete_energy`         | 管理独立的附加能量定义表。Python 用 `energies` 读全表                                               |
| `Element3D`                                                                    | `get_material(name)`、`get_energy(name)`                            | 取得工作本体。只有一种材料时可省略材料名。Python 也可通过 `block.materials`、`block.energies` 枚举  |
| 具体材料或能量项                                                               | `get_definition()`、`get_parameters()`                              | 分别读取只读定义与独立参数副本。Python 在源定义的 `parameters` 上更新参数                           |

**覆盖与叠加**　登记了材料的块要求每行至少被一种材料覆盖。多个分区重叠时，同一行的能量密度、应力与切线分别相加。互斥分区各自指定独立的行号集合。附加能量对整块各计算一次。也可以只登记附加能量，此时材料能量密度和应力查询返回零。

**准备与更新**　修改分区、增删材料和调整材料系数都在定义上完成。随后调用 `controller.initialize()` 创建新组件。直接查询本构响应前调用 `assembly.prepare()`，准备材料系数、积分几何和附加项。各组件持有的定义快照与可编辑源定义的关系见[控制器与数据所有权](controller.md)。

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

核对整体平衡时，可将 `block.get_force(u)` 的单元内力与实例及载荷的贡献逐级比较。实例和载荷的 `get_force_and_tangent(rgc)` 接收完整广义位移，归并重复的 COO 索引后，用实例贡献减去载荷贡献得到完整广义坐标下的残差与切线。见[装配与约束](assembly.md)和[力、切线与能量对照测试](../../tests/python/test_contributions.py)。

## 八种内置材料

参数列按 Python 构造顺序书写。例如构造 Neo-Hookean 材料定义时使用 `fe.NeoHookeanDefinition(fe.NeoHookeanParameters(mu, kappa))`。C++ 参数字段带 `m_` 前缀，例如 `m_mu`。准备后 C++ 使用 `get_mu()` 读取计算系数，Python 使用 `material.mu`。下表中其他字段也按同名规则访问，大小写与源码一致。

记 `J = det(F)`，`C = FᵀF`，`C̄ = J^(-2/3) C`。令 `x` 为 `C̄` 第一不变量减 3，`y` 为第二不变量减 3。超弹性材料的能量由等体积项与体积项相加。默认体积项为 `κ(J−1)²/2`，其他体积项在表中注明。涉及分数幂和对数的计算要求 `J > 0`。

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

修正不变量模型的公共本构接口见 [`InvariantHyperelastic`](../reference/materials.md#invarianthyperelastic)。上述材料均支持 [`.tfea` 存档](io.md)。Abaqus 关键字及材料常数的换算见 [INP 材料与单元](inp.md#材料与单元)。其中 `fe.ArrudaBoyceDefinition(parameters, abaqus_volume=True)` 选用 Abaqus 的体积项。默认 `abaqus_volume=False` 选用二次体积项。

## 附加能量项

[ElementEnergy](../../src/include/part/elements/dimension3/element_energy.h) 通过 `get_parent()` 访问所属实体单元。其 `prepare()` 在几何积分数据准备后执行。令 `A` 为单元节点数。这里的输入 `u_local` 为 `[E,A,3]`，即每个单元按连接表取出的位移。若已有整个零件的局部位移 `u[N,3]`，Python 可用 `u[block.definition.elems]` 得到它。

| 方法                                      | 返回值                                          | 在总响应中的位置                                                                |
| ----------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------- |
| `get_potential_energy(u_local)`           | 标量                                            | 加到块的材料能量积分上                                                          |
| `get_force_and_tangent(u_local, tangent)` | 局部力 `[E,A,3]` 和可选的局部切线 `[E,A,A,3,3]` | 与材料的局部贡献相加后，统一散布到零件自由度。关闭切线时 Python 第二项为 `None` |

## 拓扑优化组件

[拓扑模块](../../modules/topology/CMakeLists.txt)由 `TORCHFEA_ENABLE_TOPOLOGY` 控制，默认开启。Python 从 `torchfea.topology` 或 `torchfea` 导入组件。C++ 应用链接 `torchfea_topology`，使用 `torchfea::topology` 命名空间。滤波、投影、SIMP 或 RAMP 插值由调用方完成。

| 物理量         | 参数或查询                                   | 取值与作用范围                                      |
| -------------- | -------------------------------------------- | --------------------------------------------------- |
| 相对密度 `ρ`   | `material.get_volume_fraction(rho)`          | `[0,1]`，按该材料覆盖区域的参考体积权重积分         |
| 材料比例 `α`   | `WeightedMaterialParameters(material_ratio)` | `[0,1]`，缩放所包装材料的应变能密度、应力与本构切线 |
| 稳定化系数 `γ` | `FSkewPenaltyParameters(penalty_factor)`     | 非负，量纲为应力乘长度平方，通过附加能量作用于整块  |

三种字段均使用有限浮点标量、`[E,1]` 或 `[E,Q]` 张量，分别表示整块常数、每单元常数和逐积分点取值。输入均按全块行序排列，即使材料只覆盖部分单元。升阶时按[工作单元的积分规则](part.md#实体单元)确定 `Q`。每单元常数可直接广播，空间变化场按升阶后的 `block.get_gaussian_points()` 重新采样。

### WeightedMaterial

准备后，`get_material_ratio()` 返回分区内的有效比例 `[R,Q]`。`get_parameters().material_ratio` 返回原始全块输入。`get_material()` 读取基础材料本体。修改基础材料时，在源定义上更新 `block_def.get_material("matrix").material.parameters`，再重新初始化。

体积分数为 $\sum_{e,q}\rho_{eq}w_{eq}/\sum_{e,q}w_{eq}$，求和范围为材料分区，$w$ 是参考体积权重。采用惩罚插值时，`get_volume_fraction()` 仍传入插值前的物理密度。多个材料分区重叠时，分别计算各区体积分数。

### FSkewPenalty

`FSkewPenalty` 根据位移二阶导数计算稳定化能量。准备后，`get_penalty_factor()` 返回全块系数 `[E,Q]`。局部稳定化可将区域外的系数设为零。一次四面体 C3D4 的形函数二阶导数恒为零。四面体网格需要使用此项时，将零件升阶为 C3D10。零密度区域仍可能出现刚度奇异，可在材料插值中设定刚度下限。

若沿用 MorphOpt 的平滑插值，令原始场为 $s$，先计算 $t=\mathrm{clamp}((-3-s)/3,0,1)$，再传入 $\gamma=\gamma_{\max}(6t^5-15t^4+10t^3)$。形函数二阶导数、惩罚能和一致切线的推导见[拓扑优化模块设计](../design/topology.md)。

### 密度场与设计灵敏度

以下模型将一个 C3D8 单元升阶为 C3D20，在 27 个积分点上分别指定密度。基体使用三次幂插值，最小材料比例为 `1e-4`。稳定化系数随密度降低而增大。

```python
import torch
import torchfea as fe


def fields(rho):
    ratio = 1e-4 + (1 - 1e-4) * rho.pow(3)
    penalty = 0.2 * (1 - rho).square()
    return fe.WeightedMaterialParameters(ratio), fe.FSkewPenaltyParameters(penalty)


rho = torch.linspace(0.4, 0.9, 27, dtype=torch.float64).reshape(1, 27)
ratio, penalty = fields(rho)
base = fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.3))
block_def = fe.C3D8Definition([list(range(8))])
block_def.add_material(fe.WeightedMaterialDefinition(base, ratio), "matrix")
block_def.add_energy(fe.FSkewPenaltyDefinition(penalty), "void")
nodes = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
mesh = fe.PartDefinition(fe.PartParameters(nodes), order=2)
mesh.add_element(block_def, "body")
mesh.add_node_set([0, 1, 2, 3], "base")
mesh.add_surface(fe.SurfaceDefinition([("body", [0], 1)]), "top")
model = fe.AssemblyDefinition()
model.add_part(mesh, "cube")
model.add_instance(fe.InstanceDefinition("cube"), "i")
model.add_boundary(fe.BoundaryConditionDefinition("i", "base"))
model.add_load(fe.PressureDefinition("i", "top"), "pressure")
controller = fe.FEAController(model)
controller.solver.add_step(
    fe.WorkCondition("press", {"pressure": fe.PressureParameters(0.04)})
)
results = controller.solve()
assert results[0].converged
```

对收敛解分别计算材料积分能与稳定化能。材料查询使用零件局部位移，稳定化项使用按工作单元连接表排列的节点位移。

```python
assembly = controller.assembly
assembly.prepare()
block = assembly.get_part("cube").get_element("body")
matrix = block.get_material("matrix")
void = block.get_energy("void")
assert matrix.get_material_ratio().shape == (1, 27)
assert void.get_penalty_factor().shape == (1, 27)
assert block.get_shape_hessians().shape == (1, 27, 20, 3, 3)

rgc = assembly.gc_to_rgc(results[0].gc)
u = assembly.get_instance("i").get_local_displacement(rgc).reshape(-1, 3)
stabilization = void.get_potential_energy(u[block.definition.elems])
elastic = (block.get_strain_energy_density(u) * block.get_weights()).sum()
torch.testing.assert_close(block.get_potential_energy(u), elastic + stabilization)
```

在该积分点密度场上，体积分数直接依赖密度，可由 PyTorch 求导。位移范数还依赖平衡解，使用[伴随灵敏度分析](sensitivity.md)。本例的体积分数为 `0.65`，位移范数约为 `0.0616`。两种导数的形状均为 `[1,27]`。

```python
x = rho.clone().requires_grad_()
volume = matrix.get_volume_fraction(x)
volume_gradient = torch.autograd.grad(volume, x)[0]
weights = block.get_weights()
torch.testing.assert_close(volume_gradient, weights / weights.sum())


def apply_design(definition, rho):
    block = definition.get_part("cube").get_element("body")
    ratio, penalty = fields(rho)
    block.get_material("matrix").parameters = ratio
    block.get_energy("void").parameters = penalty


analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
gradient = analyzer.get_sensitivity(
    "press", rho, apply_design, lambda states: states["press"].gc.norm()
)
assert gradient.shape == rho.shape
```

多工况分析时，`get_sensitivity()` 接收工况名称列表，各工况共用同一份密度分布。每次更新密度后，调用 `apply_design(controller.definition, rho)`、`controller.initialize()` 和 `controller.solve()` 计算新的设计点。含拓扑扩展的模型使用 [`.tfea`](io.md) 保存，可直接交给 [CLI](cli.md) 求解。INP 导出器会拒绝含加权材料或附加能量的模型。滤波、投影与材料插值的计算图由优化程序重建。

### C++ 算例

[C++ 拓扑算例](../../modules/topology/example/topology_test.cpp)保留一次 C3D8 单元，在八个积分点分别设置密度。体积分数为 `0.65`，位移范数约为 `0.036165`。在启用示例和拓扑模块的[构建目录](build.md)运行以下命令。

```sh
cmake --build build/native --config Release --target topology_test --parallel 4
build/native/modules/topology/topology_test
```

Visual Studio 的程序路径为 `build/native/modules/topology/Release/topology_test.exe`。在多个材料叠加的块中，仅包装需要加权的材料。例如下列 `matrix` 接收比例 `alpha`，`fiber` 保留完整本构响应，`void` 对整块贡献一次稳定化能量。

```cpp
using namespace torchfea::topology;

block.add_material(WeightedMaterialDefinition(matrix, WeightedMaterialParameters(alpha)), "matrix");
block.add_material(fiber, "fiber");
block.add_energy(FSkewPenaltyDefinition(FSkewPenaltyParameters(gamma)), "void");
```
