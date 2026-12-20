# Python、C++ 与 C 编程接口

[说明书目录](../README.md) · [构建与安装](build.md) · [C 接口与句柄](c-api.md) · [命令行求解器](cli.md)

| 使用场景                                              | 入口                                           | 运行与链接依赖                                     |
| ----------------------------------------------------- | ---------------------------------------------- | -------------------------------------------------- |
| 建模、优化、张量后处理、定义灵敏度目标                | [Python 包](../../python/torchfea/__init__.py) | PyTorch 和 TorchFEA 动态库                         |
| 在仓库内扩展材料、单元、载荷或求解算法                | [C++20 内核](../../src/include/controller.h)   | CMake 目标 `torchfea_kernel`，使用 LibTorch 类型   |
| 在外部 C++20 程序中嵌入求解器 | [C++ 头文件接口](../cpp_api.md) | `torchfea.hpp` 和动态库，安装后链接 `TorchFEA::cpp` |
| 在外部 C 程序或其他支持 C ABI 的语言中嵌入求解器 | [C99 接口](c-api.md)                           | `torchfea.h` 和动态库，安装后链接 `TorchFEA::capi` |

```mermaid
flowchart LR
    PY["Python 组件与求解器"] --> FFI["ctypes · _ffi.py"]
    FFI --> C["C99 动态库 · torchfea_capi"]
    EXT["外部 C 程序"] --> C
    CPP["外部 C++ 程序"] --> SDK["torchfea.hpp"] --> C
    C --> K["C++ 内核 · torchfea_kernel"]
    C --> S["灵敏度模块 · torchfea_sensitivity"]
    S --> K
    APP["仓库内的 C++ 程序"] --> K
    CLI["命令行 · torchfea_cli"] --> K
    K --> T["LibTorch"]
```

各编程入口都通过 [FEAController](controller.md) 发起静力求解。Python 绑定和外部应用共用 [C 头文件](../../include/torchfea.h)中的函数。独立进程通过 [`.tfea` 模型和 `.tres` 结果](io.md)交换数据。已有模型可直接交给[命令行求解器](cli.md)检查、求解或导出。

## 悬臂梁算例

以下程序从仓库根目录读取 [beam.tfea](../../example/models/beam.tfea)，在 CPU 上依次求解 `preload` 和 `bend`，输出 `bend` 的独立自由度数和最小 Z 向位移。模型只有一个实例 `beam-1`，由 44 个节点和 10 个 C3D8 单元组成。独立位移向量 GC 有 120 项，`gc_to_rgc()` 恢复的完整位移向量 RGC 有 132 项，按节点的 X、Y、Z 分量排列。最小 Z 向位移约为 `−0.004640`。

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
    print(gc.numel(), displacement[:, 2].min().item())
else:
    print(result.name, "not converged")
```

### C++ 内核

在仓库构建树中将示例目标链接到 `torchfea_kernel`。[CMake](../../CMakeLists.txt) 将头文件搜索路径、LibTorch 依赖和类型注册所需的目标文件传递给应用。手动链接静态库时需保留全部注册代码，Linux 下可用 `-Wl,--whole-archive libtorchfea_kernel.a -Wl,--no-whole-archive`。

```cpp
#include "controller.h"

#include <iostream>

/// Reports the minimum Z displacement of beam-1 after bending.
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

`load_model()` 返回控制器的共享指针，`get_solver()` 和 `get_result()` 返回借用引用。跨轮次使用结果时，保留 `controller->solve()` 返回的结果向量。计算灵敏度时链接 [`torchfea_sensitivity`](../../modules/sensitivity/CMakeLists.txt) 并包含 `sensitivity/sensitivity_analyzer.h`，该目标会传递内核依赖。见 [C++ 压力算例](../../example/kernel/pressure_test.cpp)。

### C99

[安装 C 接口](c-api.md#构建与安装)后，下面的程序将该梁的 132 个位移分量复制到 C 数组。函数返回值表示调用状态，`info.m_converged` 表示工况收敛状态。`solver` 和 `assembly` 由控制器持有，`result`、`gc` 和 `rgc` 由调用方释放。详见[句柄生命周期](c-api.md#句柄生命周期)。

```c
#include "torchfea.h"

#include <stdio.h>

/// Reports the minimum Z displacement of the 44-node beam.
int main(void)
{
    const char *devices[] = {"cpu"};
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    torchfea_handle_assembly *assembly = NULL;
    torchfea_handle_static_result *result = NULL;
    torchfea_handle_tensor *gc = NULL;
    torchfea_handle_tensor *rgc = NULL;
    torchfea_result_info info = {0};
    size_t count = 0;
    double displacement[132] = {0};
    int code = 1;

    if (torchfea_function_FEAController_load_model("example/models/beam.tfea", devices, 1, &controller) ||
        torchfea_function_FEAController_solve(controller) ||
        torchfea_function_FEAController_get_solver(controller, &solver) ||
        torchfea_function_StaticImplicitSolver_get_result(solver, "bend", &result) ||
        torchfea_function_StaticResult_get_info(result, &info))
    {
        fprintf(stderr, "%s\n", torchfea_function_Error_get_last_error());
    }
    else if (!info.m_converged)
    {
        fprintf(stderr, "%s not converged\n", info.m_name);
    }
    else if (torchfea_function_FEAController_get_assembly(controller, &assembly) ||
             torchfea_function_StaticResult_get_gc(result, &gc) ||
             torchfea_function_Tensor_get_numel(gc, &count) ||
             torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc) ||
             torchfea_function_Tensor_copy_to_cpu(rgc, displacement, 132))
    {
        fprintf(stderr, "%s\n", torchfea_function_Error_get_last_error());
    }
    else
    {
        double minimum = displacement[2];
        for (size_t i = 5; i < 132; i += 3)
        {
            if (displacement[i] < minimum)
            {
                minimum = displacement[i];
            }
        }
        printf("%zu %.8g\n", count, minimum);
        code = 0;
    }

    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(result);
    torchfea_destroy_FEAController(controller);
    return code;
}
```

对于多实例模型，先用 `torchfea_function_Assembly_get_rgc_slice` 取得实例的起止位置，再用 `torchfea_function_Tensor_slice` 提取对应区间，按 `torchfea_function_Tensor_get_numel` 返回的元素数分配数组。完整导出过程见 [C 位移导出示例](../../example/c/output.c)。

## 常用操作对照

C 方法名省略 `torchfea_function_` 前缀。各接口的返回值类型与所有权见 [C 头文件](../../include/torchfea.h)、[Python 类型声明](../../python/torchfea/__init__.pyi)和 [C++ 类与方法索引](../reference/README.md)。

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

## Python 模块与类型提示

使用 `import torchfea as fe` 后，可从包顶层或相应子模块导入组件。子模块按功能组织，适合按类名查找和编辑器补全。

| 分组     | 常用入口                                   | 具体模块                                |
| -------- | ------------------------------------------ | --------------------------------------- |
| 装配     | `fe.assembly.InstanceDefinition`           | `torchfea.assembly.instance`            |
| 载荷     | `fe.loads.PressureDefinition`              | `torchfea.loads.pressure`               |
| 材料     | `fe.materials.LinearElasticDefinition`     | `torchfea.materials.linear_elastic`     |
| 单元     | `fe.elements.C3D20Definition`              | `torchfea.elements.dimension3.c3d20`    |
| 约束     | `fe.constraints.CoupleDefinition`          | `torchfea.constraints.couple`           |
| 边界条件 | `fe.boundarys.BoundaryConditionDefinition` | `torchfea.boundarys.boundary_condition` |
| 静力求解 | `fe.solver.StaticImplicitSolver`           | `torchfea.solver.static.solver`         |
| 灵敏度   | `fe.StaticSensitivityAnalyzer`             | `torchfea.sensitivity`                  |
| 拓扑建模 | `fe.topology.WeightedMaterialDefinition`   | `torchfea.topology.weighted_material`   |

每种组件的定义、参数和本体放在同一个模块。例如 `torchfea.loads.pressure` 提供 `PressureDefinition`、`PressureParameters` 和 `Pressure`。`fe.PressureDefinition` 和 `fe.loads.PressureDefinition` 指向同一个类。零件、曲面和 INP 分别使用 `fe.part`、`fe.surface` 和 `fe.inp`。

[Python 控制器](../../python/torchfea/controller.py)在每次 `solve()` 时向内核同步求解选项、工况树和根工况初值。首次求解时自动建立装配。修改节点、材料或拓扑后，调用 `controller.initialize()` 重建装配。各步骤的调用顺序见[完整算例](workflow.md)。

-   直接建模时，`add_*` 先接收对象，再接收可选名称，返回实际注册名。例如 `base = part.add_node_set([0, 1, 2])` 可将 `base` 直接传给边界条件。参见[零件](part.md)、[材料与拓扑优化](materials.md)、[装配](assembly.md)和[载荷](loads.md)。
-   [INP](inp.md) 可按名称提取零件或创建控制器。[存档与回放](io.md)说明模型和求解结果的读写。旧版 NPZ 使用[模型转换](compat.md)。
-   [静力求解](solver.md)按注册顺序返回结果列表。[灵敏度分析](sensitivity.md)以工况名和载荷名索引 Jacobian，以 Python 回调定义设计变量和目标函数。

包内的 [py.typed](../../python/torchfea/py.typed) 和 [`.pyi` 声明](../../python/torchfea/controller.pyi)提供属性、参数和返回类型。检查 VS Code 补全时，先核对所选解释器和 `fe.__file__` 指向的包目录。

## 状态、异常与收敛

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

接口调用成功后，逐个检查工况的 `converged`。收敛工况提供位移和配套的载荷参数，可保存为 [`.tres`](io.md#模型与结果配对)。未收敛和跳过的工况只返回状态，C 接口的 `m_has_gc` 为零，Python 的 `result.gc` 为 `None`，保存操作直接返回。

## 本地动态库与增量开发

[包配置](../../pyproject.toml)列出 Python 和 PyTorch 版本要求。运行时 PyTorch 与编译时 LibTorch 的版本、CPU 或 CUDA 构建及 C++ ABI 要匹配。`import torchfea` 时就会加载动态库，`fe.load_library()` 返回已经配置好的 `ctypes.CDLL`。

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

使用源码路径或可编辑安装时，纯 Python 修改由新进程直接读取。修改 C++ 后重新构建 `torchfea_capi` 并重启 Python 进程。安装时可用 `TORCHFEA_BUILD_DIRECTORY` 指定 [CMake 缓存目录](../../python/build_package.py)。构建 [torchfea_python](../../python/CMakeLists.txt) 目标后，将 `PYTHONPATH` 指向 `<构建目录>/python` 即可从另一环境导入生成的包。

遇到 `Missing torchfea_...` 时，检查 Python 包与动态库的源码版本。修改 C 声明后运行 `python python/generate_signatures.py` 更新绑定签名，随后用 `--check` 核对。若库文件存在却加载失败，核对 LibTorch 的依赖路径。Python 还会通过 [\_runtime.py](../../python/torchfea/_runtime.py) 查找当前环境的 MKL，显式的 `PYPARDISO_MKL_RT` 优先。运行库配置见[外部运行库](build.md#外部运行库)。

### ctypes 签名与张量传递

[接口签名生成器](../../python/generate_signatures.py)从 `torchfea.h` 生成 [\_signatures.py](../../python/torchfea/_signatures.py)。导入时，`_ffi.py` 设置每个原生函数的参数类型和返回类型。`Handle` 保留借用对象的持有者，独立句柄通过 Python 终结器释放。`tensor_handle()` 和 `tensor_value()` 通过 PyTorch 的 `torch._C._aoti` 与 C 接口的 `Tensor_from_aten`、`Tensor_to_aten` 交接 ATen 张量对象句柄，保留张量计算图。公开参数的读写遵循各组件的副本隔离约定。
