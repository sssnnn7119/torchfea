# 静力求解与工况调度

[说明书目录](../README.md) · [整体流程](workflow.md) · [灵敏度分析](sensitivity.md) · [类与方法](../reference/solver.md)

一次 `controller.solve()` 执行整棵工况树。每个工况指定一组绝对载荷，求解器从起点逐步向目标加载，收敛后返回平衡位移 `gc`。未收敛和跳过的工况只报告状态，后处理和灵敏度分析使用 `converged=True` 的结果。

## 预压、加载与卸载

本算例复用[整体流程](workflow.md)中的装配定义 `assembly`，包含零件、实例、参考点、约束、边界条件和压力载荷 `pressure`。新建的控制器独立管理工况树和工作线程配置。

```python
import torchfea as fe

options = fe.StaticOptions(tolerance=1e-8, worker_devices=("cpu", "cpu"))
controller = fe.FEAController(assembly, options)
solver = controller.solver
for name, pressure, parent in (
    ("preload", 0.005, None),
    ("bend", 0.01, "preload"),
    ("release", 0.0, "bend"),
):
    target = fe.WorkCondition(name, {"pressure": fe.PressureParameters(pressure)})
    solver.add_step(target, parent=parent)

results = controller.solve()
for result in results:
    print(result.name, result.converged, result.backend)

bend = solver.get_result("bend")
if bend.converged:
    rgc = controller.assembly.gc_to_rgc(bend.gc)
    begin, _ = controller.assembly.get_rgc_slice("RP1")
    print(rgc[begin + 4].item())
```

`bend` 以 `preload` 的平衡位移为初值，压力由 0.005 增至 0.01。`release` 以 `bend` 的平衡位移为初值，压力降至零。父子依赖关系决定三个工况顺序执行。以下示例在 `preload` 下增加一个子工况并重新求解。

```python
solver.add_step(
    fe.WorkCondition("partial", {"pressure": fe.PressureParameters(0.002)}),
    parent="preload",
)
results = controller.solve()
```

```mermaid
flowchart LR
    A["preload · 0.005"] --> B["bend · 0.01"]
    B --> C["release · 0"]
    A --> D["partial · 0.002"]
```

`preload` 收敛后，`bend` 和 `partial` 都可调度。`release` 只等 `bend` 完成。本次 `solve()` 重新计算全部已注册工况。

## 对象与调用入口

静力求解使用组合关系。`StaticImplicitSolver`、`StaticOptions` 和 `StaticResult` 都是独立类型，和[装配](assembly.md)中的有限元组件分别管理。C++ 中 [FEAController](../../src/include/controller.h) 独占一个 `std::unique_ptr<StaticImplicitSolver>`，通过 `std::shared_ptr<Assembly>` 持有常驻装配。求解器保存选项、工况树、根工况初值和最近一次求解的结果快照。它在求解期间使用控制器提供的设备装配，返回后释放局部工作区。

| 入口                                       | 作用                                                                                                            |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `FEAController(definition, options)`       | 建立控制器并配置静力求解器。第一次 `solve()` 自动初始化，提前查询自由度用 `initialize()`                        |
| `get_solver()`、Python `controller.solver` | 取得当前求解器，注册工况、配置根工况初值或查询结果                                                              |
| `set_solver(solver)`                       | 替换求解器。C++ 先构造 `unique_ptr`，再用 `std::move` 交给控制器。Python 复制选项、工况树和根工况初值，清空结果 |
| `FEAController::solve()`                   | C++ 对外的求解入口，准备装配并调用私有的 `StaticImplicitSolver::solve`                                          |
| `controller.solve()`                       | Python 求解入口。复用已初始化的装配。编辑定义后先调用 `controller.initialize()`                                 |

Python 可以用 `fe.StaticImplicitSolver(options, tolerance=1e-8, worker_devices=("cpu", "cpu"))` 建立求解器，关键字参数覆盖求解器内部的选项副本。`tol_error` 是 `tolerance` 的别名，二者选一个。

C++ 可以在创建控制器后单独配置新求解器。以下代码接在已有的 `torchfea::FEAController controller` 后面。替换求解器时，工况树和根工况初值一并替换，指向原求解器的借用引用失效。

```cpp
torchfea::StaticOptions options;
options.m_worker_devices = {torch::kCPU, torch::kCPU};
auto solver = std::make_unique<torchfea::StaticImplicitSolver>(options);
const auto pressure = std::make_shared<torchfea::PressureParameters>(
    torch::tensor(0.005, torch::kDouble));
solver->add_step({"preload", {{"pressure", pressure}}});
controller.set_solver(std::move(solver));
const auto results = controller.solve();
```

### 工况树与结果查询

[StaticImplicitSolver](../../src/include/solver/static/solver.h) 用 [`TaskScheduler::Step`](../../src/include/solver/task_scheduler.h) 保存一个 [WorkCondition](loads.md) 和可选的父工况索引。工况名至少包含一个字符并且全局唯一，父工况必须先注册。每个目标都要提供装配中全部载荷的参数。

| 方法                                 | 读写内容                                                                                                                                            |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `add_step(step, parent)`             | 登记绝对目标。省略 `parent` 新建独立根，传入已登记名称建立父子关系                                                                                  |
| `set_initial_guess(guesses)`         | 整体替换或清空根工况初值。配置适用于同一求解器后续的每次求解                                                                                        |
| `get_step_names()`                   | 按注册顺序列出名称。C++ 还可用 `get_step_count()` 和 `get_step_name(i)` 按零基索引遍历                                                              |
| `get_step(name)`、`get_parent(name)` | 查询已登记的目标工况和父名称。根的父名称是 C++ `std::nullopt` 或 Python `None`。Python 返回登记的工况对象，可在下次求解前更新其参数，名称需保持稳定 |
| `get_options()`                      | C++ 返回只读引用。Python 返回 `solver.options`，修改会在下次求解时传入内核                                                                          |
| `get_results()`、`get_result(name)`  | 按注册顺序或名称查询各工况状态和收敛结果。首次求解前结果列表为空                                                                                    |
| `get_linear_solver_backend()`        | 按注册顺序逆序查询最近使用的后端，默认值为 `"not_run"`。各工况的实际后端见 `result.backend`                                                         |

C++ 的 `get_step()` 和 `get_step_name()` 借用内部存储，追加工况后应重新取得引用。`get_result()`、`get_results()` 借用最近一次分析的快照，重新初始化、重新求解或替换求解器后需重新查询。希望保留上轮数值时，可保留 `controller.solve()` 返回的独立结果。

### 根工况初值与续算

令 `n = assembly.get_num_gc_dofs()`，此处 `assembly` 指初始化后的装配。初始解是按当前 GC 顺序排列的有限 `float64` 稠密向量 `[n]`。每个根可以单独指定，省略的根从零位移开始。子工况始终继承父工况的收敛解。初始位移仅提供 Newton 起点，载荷路径仍由工况定义。

-   Python 调用 `controller.solver.set_initial_guess({"preload": previous.gc})` 为根工况 `preload` 指定初值。参数为根工况名称到初值张量的字典。调用 `controller.solver.set_initial_guess({})` 清空配置。
-   C++ 调用 `controller.get_solver().set_initial_guess({{"preload", previous.m_gc}})`。参数类型 `torchfea::InitialGC` 是 `std::map<std::string, torch::Tensor>`。调用 `controller.get_solver().set_initial_guess({})` 可清空配置。
-   C 接口通过 [`torchfea_function_StaticImplicitSolver_set_initial_guess`](../design/CAPI.md#从-inp-配置求解) 按成对的名称和张量句柄数组设置初值，`count = 0` 时清空配置。

求解器保存初值张量的独立 CPU 数值副本。每次设置整体替换原有配置，后续每次 `controller.solve()` 均复用当前配置。初值仅保存在求解器内存中，`.tfea` 存档和模型哈希均不包含初值。热启动时，源结果与当前装配的 GC 维度和编号顺序应一致。

## 设备与任务调度

1. 控制器在关闭梯度记录的环境中，从常驻装配创建独立 CPU 副本并调用 `prepare()` 准备几何。每个额外设备从该副本通过 `shallow_copy(device)` 得到一份装配。
2. [TaskScheduler](../../src/include/solver/task_scheduler.h) 按 `worker_devices` 的顺序绑定工作线程。`("cpu", "cpu", "cuda:0")` 表示两个 CPU 工作线程和一个 CUDA 工作线程。同一设备共享已准备的几何、材料和编号，各线程独立持有载荷、当前工况和 RGC 缓冲区。只有一个工作线程时，求解直接在调用线程运行。
3. 所有根工况先进入就绪队列。等待的线程按到达顺序领取当前最早注册的就绪工况。父工况收敛后，子工况进入队列。父工况未收敛时，后代逐级跳过，其他分支继续。线程发生异常时调度停止，所有线程退出后由调用方接收异常。
4. 每个工况占用固定结果位置。求解器把收敛位移转回 CPU，子工况在其他设备上续算时使用父工况的 CPU 平衡位移。线程结束后，求解器为后续分析保留与返回值相互独立的结果快照。

完整实现见[控制器预处理](../../src/kernel/controller.cpp)、[工况调度](../../src/kernel/solver/task_scheduler.cpp)和[静力求解](../../src/kernel/solver/static/solver.cpp)。

## 增量、Newton 迭代与收敛

`StaticOptions` 的 Python 字段见下表，C++ 字段统一增加 `m_` 前缀。C++ 构造求解器时调用 `validate()`，Python 把配置传入内核时执行相同检查。

| 字段                                     | 默认值        | 作用                                                                                                               |
| ---------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------ |
| `worker_devices`                         | 单个 CPU      | C++ 空列表在构造时补一个 CPU。线程数取列表长度                                                                     |
| `initial_increment`                      | `1.0`         | 初次尝试的载荷比例，范围 `(0, 1]`。起始增量取它与 `maximum_increment` 的较小值                                     |
| `minimum_increment`、`maximum_increment` | `1e-4`、`1.0` | 缩步重试的下限与每次增量的上限。满足 `0 < minimum_increment <= maximum_increment <= 1`。最后一步可直接走完剩余比例 |
| `cutback_factor`、`growth_factor`        | `0.5`、`1.5`  | 失败后按前者缩步，成功后按后者放大下一步。前者在 `(0, 1)`，后者至少为 1                                            |
| `maximum_cutbacks`                       | `12`          | 单个工况累计失败次数达到该值时停止重试。取非负整数，成功一次仍保留累计次数                                         |
| `maximum_iteration`                      | `10000`       | 每次增量尝试的 Newton 计数限值。循环入口按已完成次数 `> maximum_iteration` 判断，因此设为零仍允许一次迭代          |
| `tolerance`                              | `1e-5`        | 正数，同时用于残差和 Newton 修正量的绝对值上限                                                                     |
| `maximum_step_length`                    | `1e10`        | 正数，限制一次线搜索实际位移增量的最大绝对分量                                                                     |

**载荷增量。** `_solve_with_cutback()` 从上一收敛增量的载荷比例 `accepted_factor` 和位移出发，对每次试算调用 `assembly.apply(parent, target, trial_factor)`。以 `bend` 为例，比例 0.5 对应压力 `0.005 + 0.5 × (0.01 - 0.005) = 0.0075`。弹簧或接触等载荷有各自的[插值规则](loads.md)。迭代未收敛或发生数值错误（`NumericalError`、`c10::LinAlgError`）时，从上一次成功增量的位移缩步重试。输入维度等配置错误直接上报。失败计数达到上限或失败的增量已到下限时，该工况停止。

**单个增量。** `_solve_iteration()` 在当前 GC 上组装残差 `R` 和切线刚度 `K`。`_solve_linear_equation()` 解 `K dGC = -R`。`_line_search()` 从 `alpha = 1` 开始，遇到上升方向先反向，再按总势能的充分下降条件和 `maximum_step_length` 检查试算点。下一轮试算将 `alpha` 减半。`alpha` 控制位移修正，`trial_factor` 指定当前试算的载荷比例。

**收敛判据。** 正常更新要求修正量 `max(abs(dGC))` 和更新前的 `max(abs(R))` 均小于 `tolerance`，其中 `dGC` 是线搜索缩放前的方向。线搜索缩到 `alpha < 1e-12` 时保留原位移，此时收敛条件为残差小于或等于容差。独立自由度数为零时直接接受该增量。

**线搜索步长与增量回退**　当 `0 < alpha < 0.1` 时，当前试算的小步计数加 1。当 `alpha ≥ 0.1` 时，计数减 5，下限为 0。计数超过 10 时，终止当前试算并缩减载荷增量。该计数与线性求解器的连续小步计数相互独立。

## 线性方程与 SparseSolver

Newton 先按刚度对角线绝对值的平方根做双侧缩放，零缩放因子用 1。记对角缩放矩阵为 `D`，缩放右端为 `b = -D⁻¹R`。求解 `(D⁻¹KD⁻¹)y = b` 后还原 `dGC = D⁻¹y`。

| 触发条件                                               | 本次线性求解                                              |
| ------------------------------------------------------ | --------------------------------------------------------- |
| 刚度值在 CPU 上                                        | 用 `auto` 选择直接法                                      |
| 其他设备，且 `max(abs(b)) < 1e-2` 或连续小步计数大于 5 | 切换至 CPU 直接法，解送回右端所在设备，清零连续小步计数   |
| 其他情况                                               | 在右端所在设备用共轭梯度法 CG。上一轮方向经缩放后用作初值 |

连续小步计数按上一轮 `alpha < 0.1` 累加，否则清零。每次增量起始的 `alpha` 取 0。计数为正时 CG 使用 `tol=1e-5`、`max_iter=3000`，否则使用 `1e-3`、`1200`。CG 的停止准则是残差平方范数小于或等于 `tol` 乘以右端平方范数。

[SparseSolver](../../src/include/solver/sparse_solver.h) 是 C++ 直接操作稀疏矩阵的接口。一个对象对应一套固定矩阵，重用分解时只更换右端。它持有 CSR 矩阵 `m_matrix`，通过 `unique_ptr<DirectFactors>` 管理直接分解。内部 `Pardiso` 和 `SparseLU<Scalar>` 继承 `DirectFactors`。

| 方法                                       | 用途                                                                                                                                                                                       |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `SparseSolver(matrix, backend="auto")`     | 接收方形 COO 或 CSR 矩阵。`auto` 在支持的 x86 平台上优先为 `float64` 矩阵使用可用的 MKL PARDISO，运行库缺失、分解或求解失败时转用 Eigen SparseLU。其他类型或平台按 SparseLU 支持的类型处理 |
| `from_coo(indices, values, size, backend)` | 用零基坐标 `[2, nnz]` 和系数 `[nnz]` 构造 `size × size` 系统，重复坐标求和                                                                                                                 |
| `factorize()`                              | 提前缓存直接分解，首次 `solve()` 也可按需分解。CG 直接使用矩阵                                                                                                                             |
| `solve(rhs, x0, tol, max_iter)`            | 右端与解均为 `[n]` 或按列排列的 `[n, k]`。CG 可传同形初值，独立调用时默认 `tol=1e-3`、`max_iter=1500`                                                                                      |
| `get_backend()`                            | 查询选择或实际后端。显式选择 `"pardiso"` 时失败抛出异常，`"scipy"` 对应 Eigen 并报告 `"sparselu"`，`"cg"` 对应迭代法                                                                       |
| `pardiso_diagnostic()`                     | 查询当前进程第一次查找 MKL 时使用的路径和加载诊断                                                                                                                                          |

[稀疏求解器实现](../../src/kernel/solver/sparse_solver.cpp)还负责把直接法的结果传回调用设备。[灵敏度分析](sensitivity.md)在 CPU 上直接分解平衡点刚度，独立于末次 Newton 选用的后端。

## 保存、重放与诊断

[StaticResult](../../src/include/solver/static/result.h) 记录单个工况的状态。字段 `model_hash`、`work_condition`、`gc`、`converged`、`backend`、`execution_device` 在 C++ 中均带 `m_` 前缀。Python 另提供 `name` 和 `gc` 的别名 `GC`。

| 状态                       | `converged` | `work_condition`       | `gc`                           |
| -------------------------- | ----------- | ---------------------- | ------------------------------ |
| 目标收敛                   | 真          | 名称和全部目标载荷参数 | CPU 上的 `float64[n]` 平衡位移 |
| 未收敛或因父工况失败而跳过 | 假          | 仅名称                 | C++ 空张量句柄，Python `None`  |

`execution_device` 记录执行设备，`backend` 记录最后使用的线性后端，初始值为 `"not_run"`。完整目标始终可由 `solver.get_step(name)` 查询。`result.save(path)` 只为收敛工况写入 [`.tres`](io.md)。读取后可直接用 `result.work_condition` 和 `result.gc` 重放平衡状态。

```python
result = solver.get_result("bend")
if result.converged:
    model = controller.assembly
    model.prepare()
    model.apply(None, result.work_condition)
    residual = model.assemble_gc_force(result.gc)
```

日志由进程共享。C++ 的 [enable_logging](../../src/include/logging.h) 分别设定控制台与追加文件的最低等级，`log_message()` 按 `LogLevel` 输出，`show_iteration_progress()` 控制单线程迭代表的显示。Python 可用 `fe.enable_logging(logging.INFO, "build/solver.log", logging.DEBUG)`，先导入 `logging` 并创建输出目录。

-   单工作线程在默认设置或控制台等级为 `INFO`、`DEBUG` 时显示迭代表。`error` 是更新前的最大残差，`energy` 与 `delta_energy` 对应接受更新后的势能和变化。`Ktime`、`linear`、`search`、`step` 分别为组装、线性求解、线搜索和本次更新的秒数，`total` 从当前试算开始计时。
-   多工作线程用带 `task`、`worker`、`device` 的日志记录进度。`DEBUG` 保留逐次迭代，`INFO` 汇总收敛工况的 `total_iter` 和 `max_error`，以及线程的任务数、忙碌时间和线程池总时间。
-   工况未收敛时，先检查回退日志和边界、约束、材料单位，再根据需要减小初始增量。

测试可参阅[工况调度、初值和后端测试](../../tests/cpp/test_static_kernel.cpp)与[结果存档测试](../../tests/cpp/test_archive.cpp)。
