# 拓扑建模模组

[C++ 算例](../../modules/topology/example/topology_test.cpp) · [逐点权重](../../modules/topology/weighted_material.h) · [空单元惩罚](../../modules/topology/fskew_penalty.h)

`WeightedMaterial` 包装一种材料，按高斯点缩放它的能量密度、应力与切线。`FSkewPenalty` 是独立的单元能量，在低密度区域抑制位移梯度的剧烈变化。两者可以分别使用，也可以由同一组设计变量驱动。

## 快速运行

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_ENABLE_TOPOLOGY=ON
cmake --build build/native --config Release --target topology_test --parallel 4
build/native/modules/topology/topology_test
```

Visual Studio 多配置构建使用 `build/native/modules/topology/Release/topology_test.exe`。示例在一个 C3D8 的八个高斯点设置不同密度，求得体积分数 0.65，位移范数约 0.036165，并输出该范数对八个密度的梯度。

**使用范围**　可使用 C++、C API 和 Python 建模。含加权材料或独立能量项的模型和求解器工况树一起保存为 `.tfea`，可直接交给命令行求解器。INP 导出会拒绝这两种定义，避免丢失计算项。线性 C3D4 的形函数二阶导数恒为零，FSkew 对它没有作用。可在 Part 定义上设置 `m_order = 2` 升阶为 C3D10。

## 1. 单元块的材料加权与附加能量配置

单元块 `body` 采用 `matrix` 与 `fiber` 两种材料的叠加响应。`matrix` 的本构响应按积分点加权，`fiber` 保留原始本构响应。`rho` 和 `gamma` 分别表示各积分点的相对密度和稳定化系数。

```cpp
#include <topology/weighted_material.h>
#include <topology/fskew_penalty.h>

using namespace torchfea;
using namespace torchfea::topology;

const auto material_ratio = [](const torch::Tensor &p_rho)
{
    return 1.e-4 + (1. - 1.e-4) * p_rho.pow(3);
};
block.add_material(WeightedMaterialDefinition(matrix, WeightedMaterialParameters(material_ratio(rho))), "matrix");
block.add_material(fiber, "fiber");
block.add_energy(FSkewPenaltyDefinition(FSkewPenaltyParameters(gamma)), "void");
```

`matrix` 与 `fiber` 均为普通材料定义。示例在调用侧定义三次幂和下限。线性插值时直接传入 `WeightedMaterialParameters(rho)`。分区沿用 `add_material` 的第三个参数。每个能量项只累加一次，与材料数量无关。`add_material` 与 `add_energy` 都可省略名称并接收返回的自动名称。

## 2. 文件与编译边界

[拓扑模组](../../modules/topology/CMakeLists.txt) 默认开启。`TORCHFEA_ENABLE_TOPOLOGY=ON` 将 `weighted_material.cpp` 和 `fskew_penalty.cpp` 编入独立的对象库 `torchfea_topology`。它公开链接 `torchfea_kernel`。C++ 应用、命令行程序和 C API 共享库通过链接 `torchfea_topology` 引入拓扑类型及其注册代码，Python 通过共享库调用拓扑接口。

使用 `-DTORCHFEA_ENABLE_TOPOLOGY=OFF` 可独立构建基础内核。此配置下，读取含拓扑定义的模型时，`FEAController::load_model()` 返回空指针，命令行返回 `2`，C API 返回 `TORCHFEA_IO_ERROR`。直接调用拓扑专用 C 接口时返回 `TORCHFEA_RUNTIME_ERROR`。

### 保存和恢复

调用 `controller.save_model("model.tfea")` 保存[定义树](ARCHITECTURE.md#定义树的读写)。`WeightedMaterialDefinition` 保存最终的 `m_material_ratio` 和被包装材料的完整定义。材料分区由单元块保存，比例张量仍按整个单元块的行顺序存储。`FSkewPenaltyDefinition` 保存 `m_penalty_factor`，同一块上的多个能量项各自保留名称。

两个实现文件分别调用 `MaterialDefinition::register_type<WeightedMaterialDefinition>()` 和 `ElementEnergyDefinition::register_type<FSkewPenaltyDefinition>()`。读取时，[`MaterialDefinition::deserialize()`](../../src/kernel/part/elements/materials/base.cpp) 根据类型名 `WeightedMaterial` 恢复材料比例和基础材料，[`ElementEnergyDefinition::deserialize()`](../../src/kernel/part/elements/dimension3/element_energy.cpp) 根据 `FSkewPenalty` 恢复惩罚系数。模型读回后可直接求解。保存某一步优化结果时，先将该步的比例和惩罚系数写回定义。外部插值和计算图由优化程序重建。

| 位置                                                                            | 职责                                                 |
| ------------------------------------------------------------------------------- | ---------------------------------------------------- |
| [weighted_material.cpp](../../modules/topology/weighted_material.cpp)           | 构建原材料，选择分区，按点缩放本构响应，计算体积分数 |
| [fskew_penalty.cpp](../../modules/topology/fskew_penalty.cpp)                   | 计算惩罚能、局部内力和一致切线                       |
| [element_energy.h](../../src/include/part/elements/dimension3/element_energy.h) | 独立单元能量的公共协议                               |
| [element_3d.cpp](../../src/kernel/part/elements/dimension3/element_3d.cpp)      | 参考构型形函数二阶导数、单元能量汇总和装配           |
| [materials/base.h](../../src/include/part/elements/materials/base.h)            | 通过 `_bind_child` 将所属单元与分区名传给子材料      |

## 3. 类结构与所有权

| 层次 | 逐点权重                                          | 独立能量                                           |
| ---- | ------------------------------------------------- | -------------------------------------------------- |
| 定义 | `WeightedMaterialDefinition : MaterialDefinition` | `FSkewPenaltyDefinition : ElementEnergyDefinition` |
| 参数 | `WeightedMaterialParameters : MaterialParameters` | `FSkewPenaltyParameters : ElementEnergyParameters` |
| 本体 | `WeightedMaterial : MaterialsBase`                | `FSkewPenalty : ElementEnergy`                     |

单元按名称管理材料和能量。加权材料持有原材料，可用 `get_material()` 编辑原材料参数。能量项通过弱引用查询所属实体单元。升阶时保留材料分区与能量定义。每个本体通过 `prepare()` 准备计算数据，`shallow_copy(device)` 共享只读输入并将计算所需的张量转到目标设备。

```text
Element3D
├── materials
│   ├── matrix   WeightedMaterial
│   │   └── 原材料
│   └── fiber    普通材料
└── energies
    └── void     FSkewPenalty
```

## 4. 接口与调用关系

1. `PartDefinition::create_component()` 创建 Part 后，绑定单元、曲面及其子组件。嵌套的加权材料和基础材料共用所属单元与材料分区名。
2. `Element3D::prepare()` 将分区行号转为索引张量。各层 `WeightedMaterial::prepare()` 通过注册名读取同一份索引，选出该分区的材料比例。参考几何准备完成后，单元再调用各能量项的 `prepare()`，此时可读取参考体积权重和形函数导数。
3. 每次求值时，单元从 Part 位移提取一次局部位移 `u`，形状为 `[E,A,3]`。材料按原有流程积分。各能量项直接接收 `u`。
4. `ElementEnergy::get_potential_energy(u)` 返回已经积分的标量。`get_force_and_tangent(u, tangent)` 返回局部内力 `[E,A,3]` 和切线 `[E,A,A,3,3]`。只求力时第二个张量未定义。
5. 单元在归并公共节点之前累加局部贡献，再沿用原有坐标变换和稀疏装配。单元块至少需要一种材料或一个独立能量项。只有能量项时，本构能量密度和一阶 Piola 应力为零，总能量、内力和切线仍包含各能量项。

同一个块可以注册多个能量项。未来的沙漏控制可实现同一套 `ElementEnergy` 接口，直接使用局部位移和几何信息，无需定义材料或依赖拓扑模组。

## 5. 逐高斯点权重与材料响应

### 5.1 输入与索引

`E` 为具名单元块的单元数，`A` 为每个单元的节点数，`Q` 为实际积分点数，`R` 为目标材料覆盖的单元数。行号从零开始，积分点顺序由原 `quadrature()` 决定。

| 单元 | C3D4 | C3D6 | C3D8 | C3D10 | C3D15 | C3D20 |
| ---- | ---- | ---- | ---- | ----- | ----- | ----- |
| `Q`  | 1    | 2    | 8    | 4     | 9     | 27    |

-   `WeightedMaterialParameters` 只包含最终材料比例 `m_material_ratio`，取值为 $\alpha\in[0,1]$。`m_penalty_factor` 为非负系数 $\gamma$。两者接受标量、`[E,1]` 或 `[E,Q]`，统一按块广播。拒绝含义不明确的一维张量、非有限值或越界值。计算时使用所属单元设备上的 float64 张量。
-   升阶后的积分点数决定最终形状。原 C3D4 的 `[E,1]` 可作为每单元常数广播到 C3D10 的四个点。空间变化场应在升阶后的 `Element3D::get_gaussian_points()` 上重新采样。禁止把旧积分点数组按长度强行重排。
-   材料有分区时，沿用 `m_material_element_indices` 的行顺序，同时选择 `F`、材料比例和积分权重。输入始终按全块编号，`WeightedMaterial::get_material_ratio()` 返回该材料有效行 `[R,Q]`。未包装的材料保持原响应。加权材料的分区不能为空。

### 5.2 逐点线性缩放

调用方从设计变量计算最终材料比例 $\alpha$。若需要 SIMP、RAMP、投影或刚度下限，在传入参数前用张量运算完成。模组直接乘以 $\alpha$，不再施加额外插值或下限。比例为零时该材料在对应点的贡献为零，可能导致整体刚度奇异。

`WeightedMaterial` 调用原材料本体，按已选出的逐点比例缩放本构响应。单元仍按原有规则求和或执行 `index_add`。令 $\alpha$ 只依赖设计变量和参考几何，在当前平衡求解期间与位移无关。

| 计算入口                                     | 操作                          | 系数广播形状    |
| -------------------------------------------- | ----------------------------- | --------------- |
| `strain_energy_density_C3`                   | $\Psi=\alpha\Psi_0$           | `[R,Q]`         |
| `material_Constitutive_C3` 的一阶 Piola 应力 | $P=\alpha P_0$                | `[R,Q,1,1]`     |
| `material_Constitutive_C3` 请求切线时        | $\mathbb C=\alpha\mathbb C_0$ | `[R,Q,1,1,1,1]` |

例如两个材料重叠时，目标应力为 $\alpha P_{\rm rubber}+P_{\rm fiber}$。保留材料自身的逐点参数功能。材料场不修改基础材料参数、积分权重、外载荷、质量密度或自由度掩码。`BodyForce` 目前输入单位体积力，是否随设计变化由载荷模型另行处理。

调用 `assembly.prepare()` 后，可通过 `WeightedMaterial::get_volume_fraction(rho)` 查询体积分数。计算设备由所属单元的参考体积权重决定。传入插值前的物理相对密度 $\rho$，按全块行号输入，形状与材料比例遵循相同的广播规则。函数在该材料的参考区域计算 $\sum_{eq}\rho_{eq}w_{eq}/\sum_{eq}w_{eq}$，其中 $w$ 已包含参考雅可比行列式。多个场的区域可能重叠，模组不通过相加给出整件体积分数。单独的体积分数目标可直接对设计变量求导，无需位移伴随方程。

## 6. 形函数二阶导数

### 6.1 内核提供参考构型的 Hessian

[现有 `make_shape`](../../src/include/part/elements/dimension3/element_3d.h) 从单项式指数、各节点系数及自然积分坐标生成值和一阶导数。新增 `make_shape_hessians` 复用同一份指数表，逐项计算自然二阶导数，同轴系数为 $n_i(n_i-1)$，异轴为 $n_i n_j$。零系数项直接跳过，保留混合偏导。

`SolidQuadrature` 增加 `m_natural_hessians`，存放每种积分规则共用的只读数据 `[Q,A,3,3]`。`make_shape_hessians` 在编译期求出六个独立分量并对称填充，`make_rule` 将结果保存在共享 CPU 积分表，`get_shape_hessians()` 按需转换到计算设备。

普通分析共享自然坐标静态表。物理导数按需在当前参考网格和设备上计算。启用惩罚后，`FSkewPenalty::prepare()` 缓存逐单元 Hessian 和加权系数。

C3D20 在编译期用八个角点的三线性函数和十二条边的二次函数生成系数。每个角点减去与它相邻的三个边中点函数各一半。形函数、一阶导数和二阶导数使用同一组系数，包含 $\xi^2\eta\zeta$、$\xi\eta^2\zeta$、$\xi\eta\zeta^2$ 三项。无约束规则立方体的形函数矩阵秩为 20，线弹性刚度矩阵秩为 54。

### 6.2 非仿射几何的坐标变换

沿用内核约定 $J_{ir}=\partial X_i/\partial \xi_r$。令 $B_{ai}=\partial N_a/\partial X_i$ 为现有 `m_gradients`，$\widehat H_{a,rs}$ 为自然坐标 Hessian，$X_{bi}$ 为单元节点的参考坐标。省略单元和积分点下标。

$$
G_{i,rs}=\sum_b X_{bi}\widehat H_{b,rs},
\qquad
H_a=J^{-T}\left(\widehat H_a-\sum_i B_{ai}G_i\right)J^{-1}.
$$

$G_i$ 描述等参几何映射的二阶变化。仅在仿射映射下可以去掉该项。畸变六面体和曲边高次单元必须保留它，才能保证仿射位移场的二阶导数为零。计算过程保留节点坐标到 $J,B,G,H$ 的自动微分路径。

| 特例                | 预期行为                                                                      |
| ------------------- | ----------------------------------------------------------------------------- |
| 原始 C3D4           | 形函数线性，$H=0$。`FSkew` 对该单元没有稳定化效果，可直接跳过。密度缩放仍有效 |
| C3D4 升阶为 C3D10   | 用升阶后的连接关系和四点积分规则计算，不沿用原块的零 Hessian                  |
| C3D6、C3D8          | 保留混合偏导，不能仅按单元阶次判断 Hessian 为零                               |
| C3D10、C3D15、C3D20 | 同时验证规则几何和移动中间节点后的曲边几何                                    |

## 7. 空单元惩罚

第一版对照 MorphOpt 的 `src/morphopt/simp/void_elements.py` 中 `SIMPElementFskew`。该项增加内部应变梯度能，使用相同的节点位移，不增加单元自由度。它不能保证任意零密度区域的切线可逆。

### 7.1 定义与离散

以 $u_{aI}$ 表示局部节点位移，$H_{a,ij}$ 表示上一节的参考 Hessian。大写 $I,J$ 是位移分量，小写 $i,j$ 是参考方向。每个积分点计算

$$
T_{Iij}=\sum_a u_{aI}H_{a,ij},
\qquad
S_{Iij}=T_{Iij}-T_{iIj},
\qquad
\Pi_v=\sum_{e,q} w_{eq}\gamma_{eq}\sum_{I,i,j}S_{Iij}^2.
$$

交换的是位移分量与第一个导数方向。交换最后两个导数方向会因 Hessian 对称而错误地得到零。按原能量定义没有额外的 $1/2$。$\gamma$ 的量纲为应力乘长度平方，$w$ 为参考体积权重。

对每个单元，局部内力和一致切线如下，式中省略单元下标。

$$
f^v_{aI}=4\sum_{q,i,j} w_q\gamma_q S_{Iij}H_{a,ij},
$$

$$
K^v_{aI,bJ}=4\sum_q w_q\gamma_q
\left(\delta_{IJ}\sum_{i,j}H_{a,ij}H_{b,ij}
-\sum_j H_{a,Jj}H_{b,Ij}\right).
$$

-   `get_potential_energy` 将 $\Pi_v$ 加到积分后的材料能。`get_strain_energy_density` 与 `get_first_piola_stress` 只报告缩放后的本构量，附加能通过 `FSkewPenalty::get_potential_energy(u)` 单独查询。
-   `Element3D::_evaluate` 在局部力展平前加 $f^v$，在 `blocks.reshape(...)` 与 `index_add` 合并前加 $K^v$。保持现有内力符号及索引，不再乘一次材料比例或积分权重。
-   `m_penalty_factor` 与 $\rho$ 独立。外部可以对同一个设计张量计算两者，也可以只提供其中之一。未配置惩罚时直接跳过。显式输入为零的可微系数仍可能有非零导数，不能按数值全零切断计算图。
-   默认缓存 $H$ 和 $w\gamma$。切线与当前位移无关，但完整块缓存占用 $9EA^2$ 个标量。第一版按请求计算，只有内力请求时不生成切线。以后根据实测再决定是否缓存。

复现 MorphOpt 的平滑惩罚可由调用方使用原始场 $s$ 构造。令 $t=\mathrm{clamp}((-3-s)/3,0,1)$，则 $\gamma=\gamma_{\max}(6t^5-15t^4+10t^3)$。这两个阈值属于调用方策略，模组只接收最终系数。

## 8. 灵敏度与多工况

[StaticSensitivityAnalyzer](../../modules/sensitivity/sensitivity_analyzer.cpp) 将装配定义副本交给 `apply_design`，再从更新后的定义创建 CPU 装配、初始化和准备计算数据。每个工况共享几何、材料与惩罚项的计算图。求解与求导使用相同设计点和插值参数。

[单元块算例](../../modules/topology/example/topology_test.cpp) 用 `apply_design(AssemblyDefinition &, const torch::Tensor &)` 从密度计算权重与惩罚系数。回调在新块中登记 `WeightedMaterialDefinition` 和 `FSkewPenaltyDefinition`，再通过 `set_part()` 将保留节点集和曲面定义的零件写入模型。已有模型可沿用同一映射。

```cpp
apply_design(controller.get_definition(), x);
auto &assembly = controller.initialize();
const auto results = controller.solve();
const StaticSensitivityAnalyzer analyzer(controller.get_definition(), results);
const auto gradient = analyzer.get_sensitivity(
    {"grip_left", "grip_right"}, x, apply_design, objective);
```

-   `controller.solve()` 在数值阶段关闭梯度。求解返回后，工作线程与临时装配持有的计算数据随之释放。若要在常驻装配上查询体积分数，先调用 `assembly.prepare()` 准备参考体积权重。
-   若目标还依赖载荷 Jacobian，沿用 `get_jacobian_sensitivity`，确保附加切线也连接到设计变量。通过求解器的 `set_initial_guess(guesses)` 按根工况名称指定初始 GC，子工况继承父工况的平衡解。所有工况共用同一份材料分布和惩罚设置。
-   只求体积分数梯度时，在启用自动微分的上下文中执行 `apply_design(controller.get_definition(), x)`、`controller.initialize()` 和 `assembly.prepare()`。随后调用 `material.get_volume_fraction(rho)`，直接通过 LibTorch 对设计张量求导。

## 9. 回归测试

```sh
cmake --build build/native --config Release --parallel 4
ctest --test-dir build/native -C Release --output-on-failure -R '^(solid_elements|solid_hessian|weighted_material|fskew|topology_sensitivity|topology_capi|topology_python|topology_cli)$'
```

| 序号 | 测试范围                                                                                                                       | 通过条件                                                                                                                                                                                    |
| ---- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | 单元能量协议和编译边界                                                                                                         | 模组开关 ON/OFF、C API 开关 ON/OFF 均能构建。关闭模组运行原有测试，开启后普通模型结果一致。检查共享库仍只导出原有公共接口                                                                   |
| 2    | [`test_weighted_material.cpp`](../../modules/topology/tests/test_weighted_material.cpp)                                        | 线弹性和 Ogden 超弹性、单一高斯点扰动、单位权重、常数半权重、外部非线性映射与物理体积分数、重叠及非连续分区。检查能量、应力、内力和切线，未选择的材料保持原值。校验非法输入、升阶和导出保护 |
| 3    | `test_solid_elements.cpp` 与 `test_solid_hessian.cpp`                                                                          | 六种单元检查 $H_a=H_a^T$、$\sum_a H_a=0$、$\sum_a X_{ai}H_a=0$。用物理坐标中心差分验证畸变 C3D8 和曲边 C3D10，模组关闭时也运行                                                              |
| 4    | [`test_fskew.cpp`](../../modules/topology/tests/test_fskew.cpp)                                                                | 无材料时可叠加多个能量项。C3D4 贡献为零。对非仿射位移验证 C3D10 等单元有非零贡献。仿射位移惩罚为零。对照能量的一、二阶自动微分及方向差分，检查切线对称、重复节点归并和实例旋转              |
| 5    | [`test_topology_sensitivity.cpp`](../../modules/topology/tests/test_topology_sensitivity.cpp) 与 `topology_test.cpp`           | 材料、惩罚分别和联合启用，比较收敛结果的伴随梯度与重新求解的中心差分。覆盖多根工况、同一 Part 多实例、重复重建、CPU 和可用的 CUDA 设备                                                      |
| 6    | `topology_sensitivity` 与 `topology_cli`                                                                                       | 同时保存逐点权重、原材料和空单元惩罚，比较恢复前后两个工况的广义坐标，再用独立命令行程序读取模型并求解                                                                                      |
| 7    | [C API](../../modules/topology/tests/test_topology_capi.c) 和 [Python](../../modules/topology/tests/test_topology_bindings.py) | 验证子定义及借用视图的生命周期、独立能量、从 C3D8 升阶至 C3D20 的拓扑模型存档和设计梯度                                                                                                     |

对端到端梯度，选取内部设计点与单位方向 $d$，比较 $\nabla J\cdot d$ 和 $[J(x+hd)-J(x-hd)]/(2h)$。两侧各自重建并收敛至相同目标载荷，扫描多个步长，避免把求解误差、接触状态切换或裁剪拐点误判为导数错误。

### 公式校核记录

设计阶段使用独立的 float64 张量计算检查了一个畸变 C3D8 的单个积分点。令节点为立方体八角加随机扰动，积分位置取自然坐标 $(0.31,-0.47,0.23)$。沿物理坐标各轴偏移 $10^{-5}$，通过 Newton 逆映射得到自然坐标，再对物理形函数梯度作中心差分。Hessian 最大绝对误差约为 $8.3\times10^{-12}$。对同一点随机位移的惩罚能直接自动微分，内力与切线的最大绝对误差分别约为 $1.3\times10^{-15}$ 和 $3.3\times10^{-16}$。

C++ 回归测试在两个独立工况中加载同一 Part 的两个实例。测试用两个差分步长分别检查权重、惩罚和联合设计的位移目标，并在联合设计中验证载荷 Jacobian 的灵敏度。检测到可用 CUDA 设备时，还会对联合设计执行 GPU 测试。
