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

`get_jacobian_sensitivity()` 允许目标同时依赖 $u$ 和 $J$。单工况分析沿用前向阶段的分解。多工况分析在前向阶段保存各工况的 $J$，伴随阶段按需重新分解当前刚度，同时只持有一份分解。

`Ldx` 表示目标对当前 GC 的偏导，`Ldy[:, j]` 表示对第 $j$ 个载荷响应列的偏导。对一个工况，先计算位移项，再累加载荷列贡献。

```text
W0 = -solve(K, Ldx)
wKdp = 0
obj_part_y = 0
for each contributing column j:
    W1 = solve(K, Ldy[:, j])
    GC_now = GC + J[:, j] * (p_j - detach(p_j))
    Kdp = dK(GC_now, p) / dp_j
    wKdp += Kdp @ W1
    obj_part_y -= d(W1ᵀ R(GC_now, p)) / dp_j
obj_total = (W0 + solve(K, wKdp))ᵀ R + obj_part_y
```

`p_j - detach(p_j)` 的值为零，对该参数的导数为一。`GC_now` 因此保留当前平衡位移的数值，并向计算图传递 $J$ 的对应列。每列的残差和刚度来自同一次组装。刚度的方向导数直接作用于稀疏 COO 数值，沿用原索引。

当 `sum(abs(Ldy[:, j])) < 1e-8` 时跳过该列。当 `sum(abs(wKdp)) > 1e-8` 时求解刚度修正项，其余情况该项取零。每个工况将 `obj_total` 对设计变量的导数累加到显式设计项，最后一个工况完成后释放共享计算图。

[中心差分校验](../guide/sensitivity.md#中心差分校验)比较指定方向上的解析导数和扰动结果。[多载荷回归测试](../../tests/python/test_contributions.py)覆盖多列响应的梯度。
