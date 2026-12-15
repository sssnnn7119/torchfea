# C++、C、Python 与命令行入口

[说明书目录](../README.md) · [整体流程](workflow.md) · [控制器与组件](controller.md) · [模型与结果文件](io.md) · [类与方法](../reference/archive.md)

四个入口使用同一套有限元内核。C++、C 和 Python 可以直接操作组件和张量，CLI 通过模型文件提交任务。

| 要完成的工作                                            | 建议入口                                               | 调用时依赖                                                           |
| ------------------------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------- |
| 在仓库中实现材料、单元、载荷或求解算法                  | [C++20 内核](../../src/include/controller.h)           | CMake 目标 `torchfea_kernel`，使用 LibTorch 类型                     |
| 将 TorchFEA 接入外部 C、C++ 程序或其他支持 C ABI 的语言 | [C99 公共接口](../../include/torchfea.h)               | 头文件 `torchfea.h` 和动态库，安装后的 CMake 目标为 `TorchFEA::capi` |
| 建模、优化、张量后处理、自定义灵敏度目标                | [Python 包](../../python/torchfea/__init__.py)         | PyTorch 和随包提供或本地编译的 TorchFEA 动态库                       |
| 对已有模型批量求解、检查或导出 ParaView 网格            | [独立命令行程序](../../applications/torchfea/main.cpp) | 可执行文件和匹配的 LibTorch 运行库                                   |

```mermaid
flowchart LR
    PY["Python 组件与求解器"] --> FFI["ctypes · _ffi.py"]
    FFI --> C["C99 动态库 · torchfea_capi"]
    EXT["外部应用"] --> C
    C --> K["C++ 内核 · torchfea_kernel"]
    C --> S["灵敏度模块 · torchfea_sensitivity"]
    S --> K
    APP["仓库内的 C++ 程序"] --> K
    CLI["命令行 · torchfea_cli"] --> K
    K --> T["LibTorch"]
```

[根目录 CMake 配置](../../CMakeLists.txt)构建 `torchfea_kernel` 和 [`torchfea_sensitivity`](../../modules/sensitivity/CMakeLists.txt) 两个静态库。CLI 链接内核。C 接口同时提供有限元计算与独立灵敏度分析。Python 通过 `ctypes` 调用 C 接口，使用 `torch.Tensor` 交换数据。跨进程传递模型和结果时，使用 `.tfea` 和 `.tres` 文件。

静力求解统一从 `FEAController` 发起。控制器根据定义构建装配，求解器管理工况树和根工况初值，调度工作线程并保存各步状态。[C 适配层](../design/CAPI.md#接口分工)按模块组织在 `src/api`，外部程序和 Python 绑定共用 `include/torchfea.h`。

## 悬臂梁算例

从仓库根目录运行以下示例。已有的 [beam.tfea](../../example/models/beam.tfea) 含一个零件 `beam`、一个实例 `beam-1`、44 个节点、10 个 C3D8 单元，求解器中有 `preload → bend` 两个工况。下面都用 CPU 求解并检查 `bend`。该模型的完整向量有 132 项，约化向量有 120 项。各接口通过收敛标志判断 `bend` 是否在目标载荷下达到平衡。

### Python

```python
import torchfea as fe

controller = fe.load_model("example/models/beam.tfea", devices="cpu")
controller.solve()
result = controller.solver.get_result("bend")
if result.converged:
    gc = result.gc
    model = controller.assembly
    rgc = model.gc_to_rgc(gc)
    begin, end = model.get_rgc_slice("beam-1")
    displacement = rgc[begin:end].reshape(-1, 3)
    print(gc.shape, displacement[:, 2].min().item())
else:
    print(result.name, "not converged")
```

这个实例的位移按节点 XYZ 顺序展开，最小 Z 向位移约为 `-0.004640`。`result.gc` 是独立广义坐标向量，按实例读取三维位移要先用 `gc_to_rgc()` 恢复完整坐标。`StaticResult` 全部字段见[静力求解](solver.md)。

### C++ 内核

使用静力灵敏度时，在 CMake 中用 `target_link_libraries(my_app PRIVATE torchfea_sensitivity)` 链接分析模块，并引入 `#include "sensitivity/sensitivity_analyzer.h"`。该目标传递内核依赖。

在仓库构建树中，让示例目标链接 `torchfea_kernel`，头文件搜索路径和 LibTorch 依赖随目标传递。CMake 将各组件的目标文件链接进最终程序，保证所有类型的注册语句都会执行。手动链接静态库时，需要完整链接内核对象，例如在 Linux 上用 `-Wl,--whole-archive libtorchfea_kernel.a -Wl,--no-whole-archive`。`FEAController::load_model` 返回共享指针，`get_solver()` 和 `get_result()` 返回借用引用。

```cpp
#include "controller.h"

#include <iostream>

int main()
{
    const auto controller = torchfea::FEAController::load_model("example/models/beam.tfea", {torch::kCPU});
    if (!controller)
    {
        return 1;
    }
    controller->solve();
    const auto &result = controller->get_solver().get_result("bend");
    if (!result.m_converged)
    {
        std::cout << result.m_work_condition.m_name << " not converged\n";
        return 1;
    }
    const auto &model = controller->get_assembly();
    const auto [begin, end] = model.get_rgc_slice("beam-1");
    const auto rgc = model.gc_to_rgc(result.m_gc);
    const auto displacement = rgc.slice(0, begin, end).reshape({-1, 3});
    std::cout << result.m_gc.numel() << ' ' << displacement.select(1, 2).min().item<double>() << '\n';
    return 0;
}
```

求解器保存本轮快照。跨轮次复用数据时，直接保留 `controller->solve()` 返回的结果向量。异常处理可参照 [C++ 压力算例](../../example/kernel/pressure_test.cpp)在入口捕获 `std::exception`。

### C99

以下程序使用 [C 头文件](../../include/torchfea.h)的实际签名。它打开模型，依次调用求解、查询和状态读取接口。`TORCHFEA_OK` 表示接口调用成功，目标工况的收敛状态由 `info.m_converged` 给出。

```c
#include "torchfea.h"

#include <stdio.h>

int main(void)
{
    const char *devices[] = {"cpu"};
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    torchfea_handle_static_result *result = NULL;
    torchfea_result_info info = {0};

    torchfea_status status =
        torchfea_function_FEAController_load_model("example/models/beam.tfea", devices, 1, &controller);
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_FEAController_solve(controller);
    }
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_FEAController_get_solver(controller, &solver);
    }
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_StaticImplicitSolver_get_result(solver, "bend", &result);
    }
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_StaticResult_get_info(result, &info);
    }
    if (status != TORCHFEA_OK)
    {
        fprintf(stderr, "%s\n", torchfea_function_Error_get_last_error());
    }
    else
    {
        printf("%s %s\n", info.m_name, info.m_converged ? "converged" : "not converged");
    }

    torchfea_destroy_StaticResult(result);
    torchfea_destroy_FEAController(controller);
    if (status == TORCHFEA_OK && info.m_converged)
    {
        return 0;
    }
    return 1;
}
```

`solver` 是控制器借出的视图，由控制器负责释放。收敛后，在销毁结果前调用 `torchfea_function_StaticResult_get_gc` 读取位移，再通过 `torchfea_function_Assembly_gc_to_rgc` 展开。`Tensor_get_shape` 和 `Tensor_copy_to_cpu` 可用于分配并填充 C 数组。每个返回的独立张量都需要调用一次 `torchfea_destroy_Tensor`。直接建模与灵敏度回调可参考 [C 压力算例](../../example/c/pressure_test.c)。

外部程序安装 SDK 后，在自己的 `CMakeLists.txt` 中使用以下配置，并通过 `CMAKE_PREFIX_PATH` 指向安装前缀。安装步骤见 [C 接口构建说明](../design/CAPI.md#构建与安装)。

```cmake
cmake_minimum_required(VERSION 3.20)
project(Beam LANGUAGES C)
find_package(TorchFEA CONFIG REQUIRED)
add_executable(beam main.c)
target_link_libraries(beam PRIVATE TorchFEA::capi)
```

### CLI

[CLI 构建配置](../../applications/torchfea/CMakeLists.txt)将 TorchFEA 版本、平台、架构和 LibTorch 版本写入文件名。下面使用 Linux x86_64 的单配置构建目录 `build/vscode`。其他平台或构建目录请将 `cli` 指向对应程序。

```sh
cli=build/vscode/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$cli" --version
"$cli" example/models/beam.tfea --info
"$cli" example/models/beam.tfea --check
"$cli" example/models/beam.tfea --device cpu -o build/example/beam-cli --export vtu
```

`--info` 只读存档元数据。`--check` 在 CPU 上准备几何并逐个施加工况，输出 `RGC=132  GC=120`。最后一条命令才求解并写入结果，重复运行请指定新的输出目录。`summary.json` 中按工况名查找 `bend`，其 `result` 字段指向单工况存档，`vtu` 字段指向可视化文件。

[parse_arguments()](../../applications/torchfea/arguments.cpp) 将选项读入 `Arguments`，由 [run()](../../applications/torchfea/application.cpp) 执行转换、检查或求解。[write_vtu()](../../applications/torchfea/vtu.cpp) 导出收敛工况的网格状态。进程退出码 0 表示操作成功，1 表示模型或执行异常，2 表示参数错误，3 表示部分工况提前停止或被跳过，4 表示输出失败。批处理要先检查退出码，再读取本次摘要。其他开关见 [CLI 使用说明](../design/cli/README.zh-CN.md)。

## 类名、句柄和错误

C 接口使用 `torchfea_create_类名`、`torchfea_function_类名_方法名` 和 `torchfea_destroy_类名`。句柄类型采用小写下划线形式，例如 `torchfea_handle_static_result`。下表的普通 C 方法省略 `torchfea_function_` 前缀。

| 操作         | C++                                                           | C                                                                                             | Python                                                            |
| ------------ | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 读模型       | `FEAController::load_model`                                   | `FEAController_load_model`                                                                    | `fe.load_model` 或 `fe.FEAController.load_model`                  |
| 初始化       | `controller.initialize()`                                     | `FEAController_initialize`                                                                    | `controller.initialize()`                                         |
| 取得装配     | `controller.get_assembly()`                                   | `FEAController_get_assembly`                                                                  | `controller.assembly`                                             |
| 根工况初值   | `controller.get_solver().set_initial_guess(guesses)`          | `StaticImplicitSolver_set_initial_guess(solver, names, values, count)`                        | `controller.solver.set_initial_guess(guesses)`                    |
| 求解         | `controller.solve()`                                          | `FEAController_solve(controller)`                                                             | `controller.solve()`                                              |
| 结果位移     | `result.m_gc`                                                 | `StaticResult_get_gc`                                                                         | `result.gc`                                                       |
| 模型哈希     | `definition.get_model_hash()`                                 | `AssemblyDefinition_get_model_hash`                                                           | `definition.get_model_hash()`                                     |
| 结果哈希     | `result.m_model_hash`                                         | `StaticResult_get_model_hash`                                                                 | `result.model_hash`                                               |
| 收敛工况     | `result.m_work_condition`                                     | `StaticResult_get_work_condition`                                                             | `result.work_condition`                                           |
| 创建分析器   | `StaticSensitivityAnalyzer(definition, results)`              | `torchfea_create_StaticSensitivityAnalyzer` 后逐步调用 `StaticSensitivityAnalyzer_add_result` | `fe.StaticSensitivityAnalyzer(definition, results)`               |
| 施加回调工况 | `state.apply()`                                               | `StaticSensitivityState_apply`                                                                | `state.apply()`                                                   |
| 读取零件节点 | `part.get_nodes()`                                            | `Part_get_nodes`                                                                              | `part.nodes` 或 `part.get_nodes()`                                |
| 更新源节点   | `definition.set_part_parameters(name, PartParameters(nodes))` | `AssemblyDefinition_set_part_parameters`                                                      | `definition.get_part(name).parameters = fe.PartParameters(nodes)` |
| 批量载荷导数 | `analyzer.get_jacobian(...)`                                  | `StaticSensitivityAnalyzer_get_jacobians`                                                     | `analyzer.get_jacobian(...)`                                      |

### 所有权与有效期

| 对象                                        | 有效期与释放责任                                                                                                         |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `Owned` 句柄                                | 调用方持有，使用对应的 `destroy` 函数释放一次。独立分析器、结果、张量和从结果取出的工况都属于此类                        |
| `Borrowed` 视图                             | 控制器销毁时它的定义、装配和求解器视图一起失效。调用 `initialize()` 后重新取得装配及其子组件，替换求解器后重新取得求解器 |
| `torchfea_result_info` 字符串、张量形状指针 | 借用所属对象的数据，需跨越对象寿命使用时先复制                                                                           |
| 回调中的借用句柄                            | 设计回调取得可写的定义，目标回调取得只读状态和装配。各句柄仅在对应回调期间有效。详见[灵敏度分析](sensitivity.md)         |

头文件的输出参数注释标明所有权。`FEAController_get_definition` 借出定义，`StaticImplicitSolver_get_result` 返回独立的结果句柄。所有具体载荷的参数都用 `torchfea_destroy_LoadParameters` 释放。对同一个控制器的操作应串行调用，多工况并行度由[求解器的工作线程](solver.md)管理。

### 状态、异常与收敛

[C 适配层](../../src/api/common.h)将内核异常转为 `torchfea_status`。失败时，在同一线程下一次返回状态码的调用前读取 `torchfea_function_Error_get_last_error()`。Python 的 [ctypes 适配层](../../python/torchfea/_ffi.py)按下表抛出异常。

| 状态值 | C 常量                      | Python 对应结果                                               |
| ------ | --------------------------- | ------------------------------------------------------------- |
| 0      | `TORCHFEA_OK`               | 返回结果值或 `None`                                           |
| 1      | `TORCHFEA_INVALID_ARGUMENT` | `ValueError`                                                  |
| 2      | `TORCHFEA_OUT_OF_RANGE`     | `KeyError`                                                    |
| 3      | `TORCHFEA_IO_ERROR`         | `OSError`                                                     |
| 4      | `TORCHFEA_OUT_OF_MEMORY`    | `MemoryError`                                                 |
| 5      | `TORCHFEA_CALLBACK_ERROR`   | `fe.Error`。Python 灵敏度回调自身抛出的异常会在调用方重新抛出 |
| 6      | `TORCHFEA_RUNTIME_ERROR`    | `fe.Error`，继承 `RuntimeError`                               |

接口调用成功后，逐个检查工况的 `converged`。收敛工况提供位移和配套的载荷参数，可保存为 [`.tres`](../reference/archive.md#模型与结果)。未收敛和跳过的工况只返回状态，C 接口的 `m_has_gc` 为零，Python 的 `result.gc` 为 `None`，保存操作直接返回。

## Python 的便利接口与类型提示

[Python 门面](../../python/torchfea/controller.py)维护可编辑的模型定义和求解器选项。`controller.initialize()` 根据定义快照构建装配，组件的模型参数只读。修改 `controller.definition` 后重新调用 `controller.initialize()`，让新坐标、材料或拓扑在新装配中生效。`controller.solve()` 首次求解时自动初始化，每轮将求解选项、工况树和根工况初值同步给内核。

-   `fe.from_inp(path)` 直接返回控制器。需要只取一个零件时，用 `fe.FeaInp.from_inp(path).to_part(name)`。`fe.load_model(path, devices="cpu")` 可覆盖存档工作线程。
-   `controller.solver.set_initial_guess(guesses)` 接受以根工况名称为键、以 GC 张量为值的字典。调用 `controller.solver.set_initial_guess({})` 清空初值。`solver.get_step_names()` 和 `get_results()` 直接返回 Python 列表。
-   `get_jacobian` 接受名称字符串或名称序列，结果按工况名和载荷名组成嵌套字典。`get_sensitivity` 和 `get_jacobian_sensitivity` 接受 Python 回调。
-   `fe.PressureDefinition` 与 `fe.loads.PressureDefinition` 指向同一个类。选择子模块可缩小编辑器的补全范围。包内的 [py.typed](../../python/torchfea/py.typed) 和 [类型声明](../../python/torchfea/controller.pyi) 为编辑器提供属性、参数和返回类型。若 VS Code 的补全缺失，先确认选中的解释器能导入目标包，再用 `fe.__file__` 核对包目录。

[接口签名生成器](../../python/generate_signatures.py)从 `torchfea.h` 生成 [\_signatures.py](../../python/torchfea/_signatures.py)。导入时，`_ffi.py` 设置每个原生函数的参数类型和返回类型。`Handle` 保留借用对象的持有者，独立句柄通过 Python 终结器释放。`tensor_handle()` 和 `tensor_value()` 通过 PyTorch 的 `torch._C._aoti` 与 C 接口的 `Tensor_from_aten`、`Tensor_to_aten` 交接 ATen 张量对象句柄，保留张量计算图。公开参数的读写遵循各组件的副本隔离约定。

## 本地动态库与增量开发

[包配置](../../pyproject.toml)指定 TorchFEA 2.0.1、Python 3.12 及以上和 PyTorch 2.9.1。运行时 PyTorch 与编译时 LibTorch 的版本、CPU 或 CUDA 构建及 C++ ABI 要匹配。`import torchfea` 时就会加载动态库，`fe.load_library()` 返回已经配置好的 `ctypes.CDLL`。

1. 设置了 `TORCHFEA_LIBRARY` 时，直接解析该文件路径。请给出完整库文件名。
2. 自动查找先从 Python 包目录内的 `libtorchfea.so`、`libtorchfea.dylib` 或 `torchfea.dll` 开始，文件名由平台决定。
3. 若从仓库的 `python/torchfea` 导入，继续按 `build/vscode`、`build/native`、`build/capi-release` 的顺序查找。每个目录先查自身，再依次查 `Release`、`RelWithDebInfo` 和 `Debug`。

例如，Linux 下已有 VS Code 的 CMake 构建目录时，下面的命令让 Python 使用当前源码和刚编译的库。

```sh
cmake --build build/vscode --target torchfea_capi --parallel 4
export PYTHONPATH="$PWD/python"
export TORCHFEA_LIBRARY="$PWD/build/vscode/libtorchfea.so"
python -c 'import torchfea as fe; print(fe.__file__); print(fe.load_library()._name)'
```

使用源码路径或可编辑安装时，纯 Python 修改由新进程直接读取。修改 C++ 后重新构建 `torchfea_capi` 并重启 Python 进程。若要把 Python 源码和库复制到构建目录供另一环境导入，可构建 [torchfea_python](../../python/CMakeLists.txt) 目标，默认包目录为 `<构建目录>/python/torchfea`。

遇到 `Missing torchfea_...` 时，检查 Python 包与动态库的源码版本。修改 C 声明后运行 `python python/generate_signatures.py` 更新绑定签名，随后用 `--check` 核对。若库文件存在却加载失败，核对 LibTorch 的依赖路径。Python 还会通过 [\_runtime.py](../../python/torchfea/_runtime.py) 查找当前环境的 MKL，显式的 `PYPARDISO_MKL_RT` 优先。更多配置见 [Python 接口说明](../design/PYTHON.md)。
