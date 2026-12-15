# 拓扑优化模块的本构加权与稳定化能量

[材料与拓扑建模](../guide/materials.md#拓扑优化组件) · [类与方法](../reference/materials.md) · [内核架构](architecture.md) · [存档与注册](archive.md)

拓扑优化模块通过两类接口参与实体单元的计算。材料加权作用于选定材料的积分点响应，稳定化能量作用于单元块的节点位移。两项可以独立使用，也可通过同一设计变量建立计算图。

## 扩展边界与数据所有权

| 扩展                                                                                  | 持有关系                                                 | 计算职责                                     |
| ------------------------------------------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------- |
| [`WeightedMaterial`](../../modules/topology/weighted_material.h) 继承 `MaterialsBase` | 持有基础材料，二者通过弱引用关联同一单元，共用材料分区名 | 根据变形梯度计算加权能量密度、应力和本构切线 |
| [`FSkewPenalty`](../../modules/topology/fskew_penalty.h) 继承 `ElementEnergy`         | 通过弱引用访问所属 `Element3D`                           | 计算积分后的稳定化能量、局部内力和一致切线   |

[`Element3D`](../../src/kernel/part/elements/dimension3/element_3d.cpp) 按名称分别持有材料与附加能量。组件创建时，[`MaterialsBase::_bind_child()`](../../src/include/part/elements/materials/base.h) 将所属单元和分区名传给基础材料。嵌套加权材料沿用相同的分区索引。

1. `Element3D::prepare()` 先把材料分区行号转为索引张量，再调用各材料的 `prepare()`。加权材料将比例展开为全块字段，按分区选行。
2. 单元完成雅可比矩阵、参考体积权重与形函数梯度的计算后，调用各附加能量的 `prepare()`。稳定化项在此阶段计算参考坐标下的形函数 Hessian。
3. `shallow_copy(device)` 共享只读定义，按设备迁移已准备的张量。组合材料递归创建基础材料的设备副本。
4. 单元每次提取局部位移 `u[E,A,3]`，将材料积分结果与各 [`ElementEnergy`](../../src/include/part/elements/dimension3/element_energy.h) 的局部贡献相加，再归并公共节点。单元块内每个能量项仅累加一次。

### 编译与存档

[`torchfea_topology`](../../modules/topology/CMakeLists.txt) 是链接 `torchfea_kernel` 的对象库。启用 `TORCHFEA_ENABLE_TOPOLOGY` 后，C++ 应用、CLI 和 C 接口共享库通过链接该目标引入两个定义类型的注册代码。Python 通过 C 接口共享库调用。基础内核提供材料和能量的公共协议以及几何导数。

| 定义                                                                         | 注册基类                  | 序列化字段                                              |
| ---------------------------------------------------------------------------- | ------------------------- | ------------------------------------------------------- |
| [`WeightedMaterialDefinition`](../../modules/topology/weighted_material.cpp) | `MaterialDefinition`      | 全块顺序的 `m_material_ratio`，随后递归写入基础材料定义 |
| [`FSkewPenaltyDefinition`](../../modules/topology/fskew_penalty.cpp)         | `ElementEnergyDefinition` | 全块顺序的 `m_penalty_factor`                           |

单元块保存材料分区、材料名称和能量项名称。关闭拓扑模块的构建读取含上述类型的模型时，`FEAController::load_model()` 返回空指针，CLI 返回退出码 `2`，C 接口返回 `TORCHFEA_IO_ERROR`。此时调用拓扑专用的 C 接口返回 `TORCHFEA_RUNTIME_ERROR`。

## 积分点加权

记 $E$ 为单元块的单元数，$R$ 为当前材料实际覆盖的单元数，$Q$ 为每单元积分点数，$A$ 为每单元节点数。变形梯度、材料比例及参考体积权重按同一分区的行序选取。比例 $\alpha$ 在平衡求解期间与位移无关，取决于设计变量或参考几何。

| `WeightedMaterial` 计算量 | 本构响应                      | 乘数形状        |
| ------------------------- | ----------------------------- | --------------- |
| 应变能密度                | $\Psi=\alpha\Psi_0$           | `[R,Q]`         |
| 第一 Piola–Kirchhoff 应力 | $P=\alpha P_0$                | `[R,Q,1,1]`     |
| 一致切线                  | $\mathbb C=\alpha\mathbb C_0$ | `[R,Q,1,1,1,1]` |

嵌套加权时各层比例相乘。不同材料分区重叠时响应相加，例如基体与纤维的总应力为 $\alpha P_{\mathrm{matrix}}+P_{\mathrm{fiber}}$。材料比例的作用范围限于被包装材料的本构响应。参考体积权重由几何映射确定，体力由载荷定义及工况确定。

## 参考构型的形函数 Hessian

[`make_shape_hessians`](../../src/include/part/elements/dimension3/element_3d.h) 与 `make_shape` 共用单项式指数和各节点系数。对单项式作二阶求导，同轴项的系数为 $n_i(n_i-1)$，异轴项为 $n_i n_j$。编译期计算六个独立分量并对称填充，`SolidQuadrature::m_natural_hessians` 在 CPU 上保存每种积分规则共用的自然坐标导数 `[Q,A,3,3]`。

[C3D20](../../src/kernel/part/elements/dimension3/c3d20.cpp) 用八个角点的三线性函数和十二个边中点的二次函数生成系数。每个角点函数减去与它相邻的三个边中点函数各一半。形函数及其一、二阶导数使用同一组系数，包含 $\xi^2\eta\zeta$、$\xi\eta^2\zeta$、$\xi\eta\zeta^2$ 三项。

### 非仿射等参映射

`Element3D::get_shape_hessians()` 将自然坐标导数变换为参考坐标导数。令 $J_{ir}=\partial X_i/\partial \xi_r$，$B_{ai}=\partial N_a/\partial X_i$，$\widehat H_{a,rs}=\partial^2 N_a/(\partial\xi_r\partial\xi_s)$。$X_{bi}$ 为节点 $b$ 的参考坐标分量。省略单元和积分点下标，几何映射的二阶导数为 $G$，形函数的物理 Hessian 为 $H$。

$$
G_{i,rs}=\sum_b X_{bi}\widehat H_{b,rs},
\qquad
H_a=J^{-T}\left(\widehat H_a-\sum_i B_{ai}G_i\right)J^{-1}.
$$

仿射几何映射满足 $G=0$。畸变六面体和曲边高次单元需要曲率修正项 $\sum_i B_{ai}G_i$，从而保证仿射位移场的二阶导数为零。节点坐标通过 $J,B,G,H$ 参与自动微分。C3D4 的 $H$ 恒为零，C3D6 和 C3D8 则具有混合偏导。升阶后的单元使用新连接表和对应积分规则。

## FSkew 稳定化能量

该离散形式沿用 MorphOpt 的 `SIMPElementFskew`。记 $u_{aI}$ 为局部节点位移，$H_{a,ij}$ 为形函数的物理 Hessian，$w$ 为含雅可比行列式的参考体积权重，$\gamma$ 为稳定化系数，量纲为应力乘长度平方。大写 $I,J$ 是位移分量，小写 $i,j$ 是参考方向。

$$
T_{Iij}=\sum_a u_{aI}H_{a,ij},
\qquad
S_{Iij}=T_{Iij}-T_{iIj},
\qquad
\Pi_v=\sum_{e,q} w_{eq}\gamma_{eq}\sum_{I,i,j}S_{Iij}^2.
$$

反对称差交换位移分量与第一个导数方向。由于 $H_{a,ij}=H_{a,ji}$，交换两个导数方向得到的差恒为零。对 $\Pi_v$ 分别求位移的一阶和二阶导数，得到局部内力与一致切线。下式省略单元下标。

$$
f^v_{aI}=4\sum_{q,i,j} w_q\gamma_q S_{Iij}H_{a,ij},
$$

$$
K^v_{aI,bJ}=4\sum_q w_q\gamma_q
\left(\delta_{IJ}\sum_{i,j}H_{a,ij}H_{b,ij}
-\sum_j H_{a,Jj}H_{b,Ij}\right).
$$

[`FSkewPenalty::prepare()`](../../modules/topology/fskew_penalty.cpp) 缓存 $H$ 和 $w\gamma$。`get_force_and_tangent()` 按需生成局部切线，完整切线占用 $9EA^2$ 个标量。`Element3D::_evaluate()` 在力向量展平和切线块归并前累加这两项，积分权重已经计入。

### 设计变量的导数

在同一设计点，所有工况共享 $\alpha$、$\gamma$ 与几何导数的计算图。当 $\gamma=0$ 时，该点的附加能量为零，但对 $\gamma$ 的导数仍可能非零，因此保留显式零系数的计算路径。含载荷 Jacobian 的目标还需要沿切线矩阵对设计变量求导，见[伴随灵敏度](../guide/sensitivity.md)。

## 回归验证

在启用拓扑模块和测试的[构建目录](../guide/build.md)执行以下命令。

```sh
ctest --test-dir build/native -C Release --output-on-failure -R '^(solid_elements|solid_hessian|weighted_material|fskew|topology_sensitivity|topology_capi|topology_python|topology_cli)$'
```

| 测试                                                                                                                                                                                     | 校核内容                                                                                                                 |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| [实体单元](../../tests/cpp/test_solid_elements.cpp)与 [Hessian](../../tests/cpp/test_solid_hessian.cpp)                                                                                  | 六种单元满足 $H_a=H_a^T$、$\sum_a H_a=0$、$\sum_a X_{ai}H_a=0$。畸变 C3D8 和曲边 C3D10 用物理坐标中心差分校验            |
| [加权材料](../../modules/topology/tests/test_weighted_material.cpp)                                                                                                                      | 线弹性与 Ogden、比例缩放、非连续及重叠分区、体积分数、升阶和导出限制                                                     |
| [FSkew](../../modules/topology/tests/test_fskew.cpp)                                                                                                                                     | 仿射位移与 C3D4 的零贡献、独立能量叠加、自动微分和方向差分、切线对称性、重复节点及实例旋转                               |
| [拓扑灵敏度](../../modules/topology/tests/test_topology_sensitivity.cpp)                                                                                                                 | 分别和联合启用材料加权与惩罚，用重算中心差分核对位移目标和载荷 Jacobian 目标的伴随梯度，覆盖多根工况与同一零件的多个实例 |
| [C 接口](../../modules/topology/tests/test_topology_capi.c)、[Python](../../modules/topology/tests/test_topology_bindings.py)、[CLI](../../modules/topology/tests/check_topology_cli.py) | 组件视图的生命周期、升阶、模型读回、梯度与独立进程求解                                                                   |
