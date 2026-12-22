# 静力平衡的伴随灵敏度

[文档目录](../README.md) · [灵敏度算例](../guide/sensitivity.md) · [分析器接口](../reference/solver.md#staticsensitivityanalyzer) · [内核架构](architecture.md)

[`StaticSensitivityAnalyzer`](../../modules/sensitivity/sensitivity_analyzer.cpp) 以装配定义和收敛结果为输入。对工况 $s$，独立广义位移为 $u_s$，载荷参数为 $p_s$，所有工况共用设计变量 $x$。在各自的平衡点有

$$
R_s(u_s,x,p_s)=0,\qquad K_s=\frac{\partial R_s}{\partial u_s}.
$$

下文对单个工况省略下标 $s$。代码中的 `GC` 对应 $u$，`m_values` 的分量顺序对应 $p$。伴随求解沿用内核对称切线的假设。每次分析在 CPU 上构建一份装配，按工况恢复载荷，逐个处理刚度分解。

## 载荷响应矩阵

`get_jacobian()` 返回平衡位移对选定载荷参数的导数 $J$。对平衡方程求导可得

$$
KJ=-\frac{\partial R}{\partial p}.
$$

`enable_load_gradients()` 将所选载荷的参数副本绑定为可求导的叶张量。`compute_jacobian()` 通过 `jvp()` 沿参数基向量求出残差导数的各列，合并右端项，用同一份[刚度分解](../guide/solver.md#线性方程与-sparsesolver)求解，再按载荷名拆分矩阵。

## 多工况标量目标

对于 $L(x,u_1,\ldots,u_m)$，先在定义副本上调用一次 `apply_design`，为各工况建立独立的位移叶张量。联合目标求值一次，反向传播得到显式设计项与各工况的位移偏导。伴随方程和总梯度为

$$
K_s^{\mathsf{T}} w_s=-\nabla_{u_s}L,\qquad
\nabla_x L=\left.\nabla_x L\right|_{u}+
\sum_s \left(\frac{\partial R_s}{\partial x}\right)^{\mathsf{T}}w_s.
$$

`get_sensitivity()` 对具有位移梯度的工况依次调用 `state.apply()`，在关闭梯度记录的作用域内分解刚度并求出 $w_s$。随后在计算图中重新组装残差，对 $w_s^{\mathsf{T}}R_s$ 反向传播。求解器的父子关系决定加载路径，目标函数使用的平衡点决定梯度求和范围。

## 含载荷 Jacobian 的目标

当目标 $L$ 同时依赖多个工况的位移和载荷响应矩阵时，所有工况先提供求值所需的响应。每个工况的切线刚度在本次灵敏度分析中至多分解一次。请求了载荷响应的工况保留各自的分解，联合目标求值后依次完成伴随回代并释放分解。仅使用位移的工况在伴随阶段按需分解。峰值内存随同时保留的分解数量增加。

对每个工况，将目标对响应列 $J_j$ 的非零偏导合并为多个右端项，一次求解各列伴随向量 $v_j$。把线性化平衡方程与 $v_j$ 收缩为标量 $D_j$。

$$
K^{\mathsf{T}}v_j=\nabla_{J_j}L,\qquad
D_j=v_j^{\mathsf{T}}\left(R_u J_j + R_{p_j}\right).
$$

求 $D_j$ 的偏导时固定 $v_j$ 和 $J_j$。`accumulate_jacobian_adjoint()` 对同一份残差计算图逐列求导，保留压力等载荷对参数的显式依赖。每列只需对标量求导，省去逐列组装刚度导数矩阵的开销。

位移偏导与各列修正项合并后，每个工况只需求解一次位移伴随方程。此处 $L_x$ 表示固定位移与载荷响应矩阵时的显式设计梯度。

$$
K_s^{\mathsf{T}}w_s=-\nabla_{u_s}L+\sum_j\nabla_{u_s}D_{s,j},\qquad
\nabla_x L=L_x+\sum_s\left(R_{s,x}^{\mathsf{T}}w_s-\sum_j\nabla_x D_{s,j}\right).
$$

[中心差分校验](../guide/sensitivity.md#中心差分校验)比较指定方向上的解析导数和扰动结果。[多工况回归测试](../../tests/python/test_contributions.py)覆盖载荷列顺序、跨工况耦合以及目标缩放后的梯度一致性。
