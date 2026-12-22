# 静力求解、线性代数与灵敏度 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/solver.md)

静力求解器管理工况树、根工况初值和结果，调度器管理任务依赖与线程，线性求解器管理矩阵与分解。独立的 [`torchfea_sensitivity` 模块](../../modules/sensitivity/) 从定义与收敛结果计算导数。另见[灵敏度算例](../guide/sensitivity.md)。

| 职责                         | 类型                                                                                   |
| ---------------------------- | -------------------------------------------------------------------------------------- |
| Newton、步长与工作线程选项   | [`StaticOptions`](solver.md#staticoptions)                                             |
| 隐式静力求解器               | [`StaticImplicitSolver`](solver.md#staticimplicitsolver)                               |
| 任务依赖与工作线程           | [`TaskScheduler`](solver.md#taskscheduler)                                             |
| 注册工况及父索引             | [`TaskScheduler::Step`](solver.md#taskschedulerstep)                                   |
| 单次增量的迭代计数和后端记录 | [`StaticImplicitSolver::IterationState`](solver.md#staticimplicitsolveriterationstate) |
| 单个工况的状态与平衡解       | [`StaticResult`](solver.md#staticresult)                                               |
| 平衡解上的载荷与设计导数     | [`StaticSensitivityAnalyzer`](solver.md#staticsensitivityanalyzer)                     |
| 目标回调中的单工况视图       | [`StaticSensitivityState`](solver.md#staticsensitivitystate)                           |
| 触发缩步重试的数值错误       | [`NumericalError`](solver.md#numericalerror)                                           |
| 稀疏矩阵的分解和求解         | [`SparseSolver`](solver.md#sparsesolver)                                               |
| 线性求解后端选择             | [`SparseSolver::Backend`](solver.md#sparsesolverbackend)                               |
| 日志级别                     | [`LogLevel`](solver.md#loglevel)                                                       |

## 类型与成员

### StaticOptions

[C++ 声明](../../src/include/solver/static/solver.h#L18) · [Python 类型](../../python/torchfea/solver/static/solver.pyi#L9)

-   值成员　`m_maximum_iteration`、`m_tolerance`、`m_initial_increment`、`m_maximum_increment`、`m_minimum_increment`、`m_cutback_factor`、`m_growth_factor`、`m_maximum_cutbacks`、`m_worker_devices`、`m_maximum_step_length`

| 方法                                                                | 作用                           |
| ------------------------------------------------------------------- | ------------------------------ |
| [`validate()`](../../src/include/solver/static/solver.h#L32)        | 校验收敛、迭代和加载增量控制   |
| [`serialize(p_out)`](../../src/include/solver/static/solver.h#L36)  | 写入求解选项与工作设备         |
| [`deserialize(p_in)`](../../src/include/solver/static/solver.h#L41) | 读取存档中的求解选项与工作设备 |

### StaticImplicitSolver

[C++ 声明](../../src/include/solver/static/solver.h#L45) · [Python 类型](../../python/torchfea/solver/static/solver.pyi#L36)

-   构造　[`StaticImplicitSolver(p_options)`](../../src/include/solver/static/solver.h#L51)
-   值成员　`m_options` → `StaticOptions`、`m_steps` → `TaskScheduler::Step`、`m_initial_guess` → `InitialGC`、`m_results` → `StaticResult`、`m_indices`

| 方法与访问范围                                                                                                                            | 作用                                                                      |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [`serialize(p_out)`](../../src/include/solver/static/solver.h#L55)                                                                        | 写入求解设置、工况顺序、各工况的全部载荷参数及父工况名                    |
| [`deserialize(p_in, p_devices)`](../../src/include/solver/static/solver.h#L61)                                                            | 按保存的顺序恢复求解器和工况树，可指定工作设备                            |
| [`get_linear_solver_backend()`](../../src/include/solver/static/solver.h#L67)                                                             | 按登记顺序取最后一个已执行工况的线性求解后端                              |
| [`get_step_count()`](../../src/include/solver/static/solver.h#L70)                                                                        | 读取登记工况总数                                                          |
| [`get_step_name(p_index)`](../../src/include/solver/static/solver.h#L76)                                                                  | 用登记顺序的零基索引读取工况名                                            |
| [`get_options()`](../../src/include/solver/static/solver.h#L81)                                                                           | 借用求解选项                                                              |
| [`get_step_names()`](../../src/include/solver/static/solver.h#L86)                                                                        | 按登记顺序列出全部工况名                                                  |
| [`get_parent(p_name)`](../../src/include/solver/static/solver.h#L92)                                                                      | 返回父工况名，根工况返回空可选值                                          |
| [`get_step(p_name)`](../../src/include/solver/static/solver.h#L98)                                                                        | 按名称读取目标工况                                                        |
| [`get_results()`](../../src/include/solver/static/solver.h#L106)                                                                          | 按登记顺序借用整组求解结果                                                |
| [`get_result(p_name)`](../../src/include/solver/static/solver.h#L113)                                                                     | 按名称读取最近一次求解的工况结果                                          |
| [`add_step(p_step, p_parent)`](../../src/include/solver/static/solver.h#L119)                                                             | 按名称登记绝对目标及可选父工况                                            |
| [`set_initial_guess(p_initial_guess)`](../../src/include/solver/static/solver.h#L125)                                                     | 以独立 CPU 副本替换根工况初值，后续求解复用当前配置。传入空映射时清空初值 |
| 私有 · [`clear_results()`](../../src/include/solver/static/solver.h#L144)                                                                 | 控制器重新初始化装配时清空旧结果                                          |
| 私有 · [`solve(p_models)`](../../src/include/solver/static/solver.h#L150)                                                                 | 调用调度器，选取根初值或父工况解，按登记顺序写入结果                      |
| 私有 · [`_solve_with_cutback(p_assembly, p_index, p_GC, p_label)`](../../src/include/solver/static/solver.h#L160)                         | 逐增量加载，试算失败时缩小增量重试                                        |
| 私有 · [`_line_search(p_assembly, p_GC0, p_dGC, p_R, p_energy0, p_label)`](../../src/include/solver/static/solver.h#L172)                 | 试算位移修正，按势能和步长条件缩放                                        |
| 私有 · [`_solve_iteration(p_assembly, p_GC, p_state)`](../../src/include/solver/static/solver.h#L184)                                     | 在当前载荷增量上求 Newton 平衡                                            |
| 私有 · [`_solve_linear_equation(p_state, p_K_indices, p_K_values, p_R, p_alpha0, p_dGC0)`](../../src/include/solver/static/solver.h#L195) | 求本次 Newton 位移方向                                                    |

### TaskScheduler

[C++ 声明](../../src/include/solver/task_scheduler.h#L15) · [调度实现](../../src/kernel/solver/task_scheduler.cpp)

-   构造　[`TaskScheduler(p_devices, p_models)`](../../src/include/solver/task_scheduler.h#L28) 按设备列表绑定工作线程。相同设备共享几何和材料，每个线程独立持有载荷和 RGC 缓冲区。
-   共享持有　`m_workers` → `Assembly`

[`run(p_steps, p_execute)`](../../src/include/solver/task_scheduler.h#L34) 记录工作设备的调用方流，按父子依赖分配就绪任务。回调接收工作装配、工况索引和日志标识，返回收敛标志。父工况收敛后调度子工况，失败时跳过后代。调度器在所有线程退出后返回或传递异常。

### TaskScheduler::Step

[C++ 声明](../../src/include/solver/task_scheduler.h#L19)

-   值成员　`m_condition` → `WorkCondition` 保存绝对目标，`m_parent` 为父工况的登记索引，根工况取空值。

### StaticImplicitSolver::IterationState

[C++ 声明](../../src/include/solver/static/solver.h#L129)

-   值成员　`m_iter_now`、`m_low_alpha_count`、`m_backend`、`m_label`

### StaticResult

[C++ 声明](../../src/include/solver/static/result.h#L11) · [Python 类型](../../python/torchfea/solver/static/result.pyi#L8)

-   值成员　`m_model_hash`、`m_work_condition` → `WorkCondition`、`m_converged`、`m_backend`、`m_execution_device`
-   张量　`m_gc` 为收敛工况的 CPU 平衡位移。未收敛和跳过的工况只保留状态和工况名，`m_gc` 为空。

| 方法                                                           | 作用                                                       |
| -------------------------------------------------------------- | ---------------------------------------------------------- |
| [`save(p_path)`](../../src/include/solver/static/result.h#L23) | 仅为已收敛工况保存模型哈希、目标载荷、平衡位移、后端和设备 |
| [`load(p_path)`](../../src/include/solver/static/result.h#L29) | 从 `.tres` 恢复平衡解，收敛标志为真                        |

### StaticSensitivityAnalyzer

[C++ 声明](../../modules/sensitivity/sensitivity_analyzer.h#L42) · [Python 类型](../../python/torchfea/sensitivity.pyi#L21)

-   构造　[`StaticSensitivityAnalyzer(p_definition, p_results)`](../../modules/sensitivity/sensitivity_analyzer.h#L48)
-   共享持有　`m_definition` → `const AssemblyDefinition`，构造时深拷贝源定义
-   值成员　`m_model_hash`、`m_results` → `StaticResult`

| 方法与访问范围                                                                                                                              | 作用                                                                 |
| ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| [`add_result(p_result)`](../../modules/sensitivity/sensitivity_analyzer.h#L53)                                                              | 核对模型哈希，按名称保存工况结果                                     |
| [`get_jacobian(p_steps, p_loads)`](../../modules/sensitivity/sensitivity_analyzer.h#L61)                                                    | 计算各工况的 GC 对指定载荷参数的导数矩阵                             |
| [`get_sensitivity(p_steps, p_design, p_apply_design, p_objective)`](../../modules/sensitivity/sensitivity_analyzer.h#L71)                   | 逐工况分解刚度并累加标量目标的设计梯度                               |
| [`get_jacobian_sensitivity(p_steps, p_loads, p_design, p_apply_design, p_objective, p_columns)`](../../modules/sensitivity/sensitivity_analyzer.h#L90) | 对含载荷响应矩阵的目标求设计梯度。每个工况的正向和伴随求解共用刚度分解 |
| 私有 · [`_build_assembly(p_design, p_apply_design)`](../../modules/sensitivity/sensitivity_analyzer.h#L101)                                 | 从定义构建数值或可微 CPU 装配，分配自由度并准备计算数据              |
| 私有 · [`_get_results(p_steps, p_loads)`](../../modules/sensitivity/sensitivity_analyzer.h#L110)                                            | 按名称筛选已收敛步骤，核对指定载荷                                   |

### StaticSensitivityState

[C++ 声明](../../modules/sensitivity/sensitivity_analyzer.h#L15) · [Python 类型](../../python/torchfea/sensitivity.pyi#L8)

-   构造　`StaticSensitivityState(p_assembly, p_result)` 从收敛结果复制平衡位移，借用装配和工况
-   借用　`m_assembly` → `Assembly`、`m_work_condition` → `const WorkCondition`
-   工况独立张量　`m_gc`、`m_jacobian`

[`apply()`](../../modules/sensitivity/sensitivity_analyzer.h#L30) 在共享装配上施加本工况，C++ 返回 `const Assembly &`，Python 返回只读的 `Assembly` 视图。各工况复用同一组载荷组件和 RGC 工作区，读取当前载荷值后再切换到其他工况。

### NumericalError

[C++ 声明](../../src/include/solver/sparse_solver.h#L15)

继承 `std::runtime_error`，标识稀疏求解失败、Newton 方向含非有限值等数值问题。静力求解器遇到 `NumericalError` 或 `c10::LinAlgError` 时缩小加载增量并重试。

### SparseSolver

[C++ 声明](../../src/include/solver/sparse_solver.h#L22) · [Python 类型](../../python/torchfea/solver/sparse_solver.pyi#L3)

-   构造　[`SparseSolver(p_matrix, p_backend)`](../../src/include/solver/sparse_solver.h#L45)
-   张量　`m_matrix`
-   值成员　`m_backend`、`m_lock`
-   独占　`m_pardiso` → `DirectFactors`、`m_sparse_lu` → `DirectFactors`

| 方法与访问范围                                                                                              | 作用                                             |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| [`get_backend()`](../../src/include/solver/sparse_solver.h#L53)                                             | 分解前返回请求的后端，分解后返回实际使用的后端   |
| [`from_coo(p_indices, p_values, p_size, p_backend)`](../../src/include/solver/sparse_solver.h#L62)          | 将 COO 条目按坐标求和，建立方阵及对应求解器      |
| [`pardiso_diagnostic()`](../../src/include/solver/sparse_solver.h#L68)                                      | 查询 PARDISO 可用性与诊断信息                    |
| [`factorize()`](../../src/include/solver/sparse_solver.h#L71)                                               | 为重复求解准备可复用的直接法分解                 |
| [`solve(p_rhs, p_x0, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L80)                     | 解向量或多列右端项，返回各列解                   |
| 私有 · [`_factorize()`](../../src/include/solver/sparse_solver.h#L101)                                      | 执行当前后端的分解                               |
| 私有 · [`_handle_pardiso_failure(p_error)`](../../src/include/solver/sparse_solver.h#L106)                  | 释放 PARDISO 资源，执行对应的回退策略            |
| 私有 · [`_solve_array(p_rhs)`](../../src/include/solver/sparse_solver.h#L112)                               | 复用或创建分解，求解 CPU 上的右端项              |
| 私有 · [`_solve_cg(p_rhs, p_x0, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L121)         | 按列执行共轭梯度求解                             |
| 私有 · [`_cg_vector(p_matrix, p_b, p_x, p_tol, p_max_iter)`](../../src/include/solver/sparse_solver.h#L132) | 用共轭梯度法解单列右端项，按相对残差平方判断收敛 |

### SparseSolver::Backend

[C++ 声明](../../src/include/solver/sparse_solver.h#L25)

-   枚举值　`automatic`、`pardiso`、`scipy`、`cg`

### LogLevel

[C++ 声明](../../src/include/logging.h#L10)

-   枚举值　`debug`、`info`、`warning`、`error`
