# 静力求解、线性代数与灵敏度 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/solver.md)

求解器管理工况树和结果，线性求解器管理矩阵与分解。独立的 [`torchfea_sensitivity` 模块](../../modules/sensitivity/) 从定义与收敛结果计算导数。另见[灵敏度算例](../guide/sensitivity.md)。

| 职责                         | 类型                                                                                   |
| ---------------------------- | -------------------------------------------------------------------------------------- |
| Newton、步长与工作线程选项   | [`StaticOptions`](solver.md#staticoptions)                                             |
| 隐式静力求解器               | [`StaticImplicitSolver`](solver.md#staticimplicitsolver)                               |
| 注册工况及父索引             | [`StaticImplicitSolver::Step`](solver.md#staticimplicitsolverstep)                     |
| 单次增量的迭代计数和后端记录 | [`StaticImplicitSolver::IterationState`](solver.md#staticimplicitsolveriterationstate) |
| 单个工况最后接受的状态       | [`StaticResult`](solver.md#staticresult)                                               |
| 平衡解上的载荷与设计导数     | [`StaticSensitivityAnalyzer`](solver.md#staticsensitivityanalyzer)                     |
| 目标回调中的单工况视图       | [`StaticSensitivityState`](solver.md#staticsensitivitystate)                           |
| 稀疏矩阵的分解和求解         | [`SparseSolver`](solver.md#sparsesolver)                                               |
| 线性求解后端选择             | [`SparseSolver::Backend`](solver.md#sparsesolverbackend)                               |
| 日志级别                     | [`LogLevel`](solver.md#loglevel)                                                       |

## 类型与成员

### StaticOptions

[C++ 声明](../../src/include/solver/static/solver.h#L19) · [Python 类型](../../python/torchfea/solver/static/solver.pyi#L9)

-   值成员　`m_maximum_iteration`、`m_tolerance`、`m_initial_increment`、`m_maximum_increment`、`m_minimum_increment`、`m_cutback_factor`、`m_growth_factor`、`m_maximum_cutbacks`、`m_worker_devices`、`m_maximum_step_length`

| 方法                                                                | 作用                           |
| ------------------------------------------------------------------- | ------------------------------ |
| [`validate()`](../../src/include/solver/static/solver.h#L33)        | 校验收敛、迭代和加载增量控制   |
| [`serialize(p_out)`](../../src/include/solver/static/solver.h#L37)  | 写入求解选项与工作设备         |
| [`deserialize(p_in)`](../../src/include/solver/static/solver.h#L42) | 读取存档中的求解选项与工作设备 |

### StaticImplicitSolver

[C++ 声明](../../src/include/solver/static/solver.h#L46) · [Python 类型](../../python/torchfea/solver/static/solver.pyi#L36)

-   构造　[`StaticImplicitSolver(p_options)`](../../src/include/solver/static/solver.h#L52)
-   值成员　`m_options` → `StaticOptions`、`m_steps` → `Step`、`m_results` → `StaticResult`、`m_indices`

| 方法与访问范围                                                                                                                            | 作用                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| [`serialize(p_out)`](../../src/include/solver/static/solver.h#L56)                                                                        | 写入求解设置、工况顺序、各工况的全部载荷参数及父工况名 |
| [`deserialize(p_in, p_devices)`](../../src/include/solver/static/solver.h#L62)                                                            | 按保存的顺序恢复求解器和工况树，可指定工作设备         |
| [`get_linear_solver_backend()`](../../src/include/solver/static/solver.h#L68)                                                             | 按登记顺序取最后一个已执行工况的线性求解后端           |
| [`get_step_count()`](../../src/include/solver/static/solver.h#L71)                                                                        | 读取登记工况总数                                       |
| [`get_step_name(p_index)`](../../src/include/solver/static/solver.h#L77)                                                                  | 用登记顺序的零基索引读取工况名                         |
| [`get_options()`](../../src/include/solver/static/solver.h#L82)                                                                           | 借用求解选项                                           |
| [`get_step_names()`](../../src/include/solver/static/solver.h#L87)                                                                        | 按登记顺序列出全部工况名                               |
| [`get_parent(p_name)`](../../src/include/solver/static/solver.h#L93)                                                                      | 返回父工况名，根工况返回空可选值                       |
| [`get_step(p_name)`](../../src/include/solver/static/solver.h#L99)                                                                        | 按名称读取目标工况                                     |
| [`get_results()`](../../src/include/solver/static/solver.h#L107)                                                                          | 按登记顺序借用整组求解结果                             |
| [`get_result(p_name)`](../../src/include/solver/static/solver.h#L114)                                                                     | 按名称读取最近一次求解的工况结果                       |
| [`add_step(p_step, p_parent)`](../../src/include/solver/static/solver.h#L120)                                                             | 按名称登记绝对目标及可选父工况                         |
| 私有 · [`solve(p_models, p_gc0)`](../../src/include/solver/static/solver.h#L149)                                                          | 向工作线程分配就绪的工况，按登记顺序写入结果           |
| 私有 · [`_solve_with_cutback(p_assembly, p_index, p_GC, p_label)`](../../src/include/solver/static/solver.h#L160)                         | 逐增量加载，试算失败时缩小增量重试                     |
| 私有 · [`_line_search(p_assembly, p_GC0, p_dGC, p_R, p_energy0, p_label)`](../../src/include/solver/static/solver.h#L172)                 | 试算位移修正，按势能和步长条件缩放                     |
| 私有 · [`_solve_iteration(p_assembly, p_GC, p_state)`](../../src/include/solver/static/solver.h#L184)                                     | 在当前载荷增量上求 Newton 平衡                         |
| 私有 · [`_solve_linear_equation(p_state, p_K_indices, p_K_values, p_R, p_alpha0, p_dGC0)`](../../src/include/solver/static/solver.h#L195) | 求本次 Newton 位移方向                                 |

### StaticImplicitSolver::Step

[C++ 声明](../../src/include/solver/static/solver.h#L124)

-   值成员　`m_condition` → `WorkCondition`、`m_parent`

### StaticImplicitSolver::IterationState

[C++ 声明](../../src/include/solver/static/solver.h#L131)

-   值成员　`m_iter_now`、`m_low_alpha_count`、`m_backend`、`m_label`

### StaticResult

[C++ 声明](../../src/include/solver/static/result.h#L11) · [Python 类型](../../python/torchfea/solver/static/result.pyi#L8)

-   值成员　`m_model_hash`、`m_work_condition` 与 `m_accepted_condition` → `WorkCondition`、`m_converged`、`m_factor`、`m_backend`、`m_execution_device`
-   张量　`m_gc`

| 方法                                                                       | 作用                                                 |
| -------------------------------------------------------------------------- | ---------------------------------------------------- |
| [`get_accepted_condition()`](../../src/include/solver/static/result.h#L23) | 取得与 GC 配对的载荷，收敛时复用目标，跳过时为空     |
| [`save(p_path)`](../../src/include/solver/static/result.h#L31)             | 保存模型哈希、目标、位移、状态和提前停止时的实际载荷 |
| [`load(p_path)`](../../src/include/solver/static/result.h#L37)             | 从结果文件读取一个独立状态                           |

### StaticSensitivityAnalyzer

[C++ 声明](../../modules/sensitivity/sensitivity_analyzer.h#L42) · [Python 类型](../../python/torchfea/sensitivity.pyi#L23)

-   构造　[`StaticSensitivityAnalyzer(p_definition, p_results)`](../../modules/sensitivity/sensitivity_analyzer.h#L48)
-   值成员　`m_definition` → `AssemblyDefinition`、`m_model_hash`、`m_results` → `StaticResult`

| 方法与访问范围                                                                                                                              | 作用                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| [`add_result(p_result)`](../../modules/sensitivity/sensitivity_analyzer.h#L53)                                                              | 核对模型哈希，按名称保存工况结果                        |
| [`get_jacobian(p_steps, p_loads)`](../../modules/sensitivity/sensitivity_analyzer.h#L61)                                                    | 计算各工况的 GC 对指定载荷参数的导数矩阵                |
| [`get_sensitivity(p_steps, p_design, p_apply_design, p_objective)`](../../modules/sensitivity/sensitivity_analyzer.h#L71)                   | 在选定平衡解上对标量目标求设计梯度                      |
| [`get_jacobian_sensitivity(p_steps, p_loads, p_design, p_apply_design, p_objective)`](../../modules/sensitivity/sensitivity_analyzer.h#L85) | 对含载荷响应矩阵的标量目标求设计梯度                    |
| 私有 · [`_build_assembly(p_design, p_apply_design)`](../../modules/sensitivity/sensitivity_analyzer.h#L101)                                 | 从定义构建数值或可微 CPU 装配，分配自由度并准备计算数据 |
| 私有 · [`_get_results(p_steps, p_loads)`](../../modules/sensitivity/sensitivity_analyzer.h#L110)                                            | 按名称筛选已收敛步骤，核对指定载荷                      |

### StaticSensitivityState

[C++ 声明](../../modules/sensitivity/sensitivity_analyzer.h#L15) · [Python 类型](../../python/torchfea/sensitivity.pyi#L8)

-   构造　`StaticSensitivityState(p_assembly, p_result)` 从收敛结果复制平衡位移，借用装配和工况
-   借用　`m_assembly` → `Assembly`、`m_work_condition` → `const WorkCondition`
-   工况独立张量　`m_gc`、`m_jacobian`

`get_assembly()` 在共享装配上施加本工况，并返回 `const Assembly &`。Python 对应属性为 `state.assembly`。各工况复用同一组载荷组件和 RGC 工作区，读取当前载荷值后再切换到其他工况。

### SparseSolver

[C++ 声明](../../src/include/solver/sparse_solver.h#L14) · [Python 类型](../../python/torchfea/solver/sparse_solver.pyi#L3)

-   构造　[`SparseSolver(p_matrix, p_backend)`](../../src/include/solver/sparse_solver.h#L37)
-   张量　`m_matrix`
-   值成员　`m_backend`、`m_lock`
-   独占　`m_pardiso` → `DirectFactors`、`m_sparse_lu` → `DirectFactors`

| 方法与访问范围                                                                                              | 作用                                             |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| [`get_backend()`](../../src/include/solver/sparse_solver.h#L45)                                             | 分解前返回请求的后端，分解后返回实际使用的后端   |
| [`from_coo(p_indices, p_values, p_size, p_backend)`](../../src/include/solver/sparse_solver.h#L54)          | 将 COO 条目按坐标求和，建立方阵及对应求解器      |
| [`pardiso_diagnostic()`](../../src/include/solver/sparse_solver.h#L60)                                      | 查询 PARDISO 可用性与诊断信息                    |
| [`factorize()`](../../src/include/solver/sparse_solver.h#L63)                                               | 为重复求解准备可复用的直接法分解                 |
| [`solve(p_rhs, p_x0, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L72)                     | 解向量或多列右端项，返回各列解                   |
| 私有 · [`_factorize()`](../../src/include/solver/sparse_solver.h#L93)                                       | 执行当前后端的分解                               |
| 私有 · [`_handle_pardiso_failure(p_error)`](../../src/include/solver/sparse_solver.h#L98)                   | 释放 PARDISO 资源，执行对应的回退策略            |
| 私有 · [`_solve_array(p_rhs)`](../../src/include/solver/sparse_solver.h#L104)                               | 复用或创建分解，求解 CPU 上的右端项              |
| 私有 · [`_solve_cg(p_rhs, p_x0, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L113)         | 按列执行共轭梯度求解                             |
| 私有 · [`_cg_vector(p_matrix, p_b, p_x, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L124) | 用共轭梯度法解单列右端项，按相对残差平方判断收敛 |

### SparseSolver::Backend

[C++ 声明](../../src/include/solver/sparse_solver.h#L17)

-   枚举值　`automatic`、`pardiso`、`scipy`、`cg`

### LogLevel

[C++ 声明](../../src/include/logging.h#L10)

-   枚举值　`debug`、`info`、`warning`、`error`
