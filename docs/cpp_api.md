# TorchFEA C++20 接口

[入口头文件](../include/torchfea.hpp) · [完整示例](../example/cpp/basic.cpp) · [接口测试](../tests/cpp_api/test_api.cpp) · [C API](guide/c-api.md)

`torchfea::api` 通过公开的 `torchfea.h` 调用 TorchFEA 动态库。封装全部位于头文件中，常规调用无需包含 LibTorch 或内核头文件。构建和运行 TorchFEA 动态库仍需要匹配的 LibTorch。

## 构建与安装

按[构建说明](guide/build.md)准备 LibTorch，在仓库根目录执行以下命令。保留默认开启的 `TORCHFEA_BUILD_CAPI`。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_EXAMPLES=ON -DTORCHFEA_BUILD_PYTHON=OFF -DTORCHFEA_BUILD_CLI=OFF -DBUILD_TESTING=ON
cmake --build build/native --config Release --target torchfea_capi example_torchfea_cpp test_torchfea_cpp_api test_torchfea_cpp_tensor test_torchfea_cpp_sensitivity --parallel
ctest --test-dir build/native -C Release -L cpp_api --output-on-failure
cmake --install build/native --config Release --prefix build/sdk
```

外部工程将 `CMAKE_PREFIX_PATH` 指向安装前缀 `build/sdk` 的绝对路径。运行时需让系统能找到 TorchFEA 动态库及其[运行依赖](guide/build.md#外部运行库)。

```cmake
cmake_minimum_required(VERSION 3.20)
project(beam LANGUAGES CXX)
find_package(TorchFEA CONFIG REQUIRED)
add_executable(beam main.cpp)
target_link_libraries(beam PRIVATE TorchFEA::cpp)
```

`TorchFEA::cpp` 传递 C++20 和 `TorchFEA::capi`。源码子目录构建也可以使用这个目标。

## 静力求解

从仓库根目录运行以下 `main.cpp`，读取[悬臂梁模型](../example/models/beam.tfea)并输出独立位移向量的长度。[完整示例](../example/cpp/basic.cpp)还展示了如何从节点、材料、边界条件和工况开始建模。

```cpp
#include <torchfea.hpp>
#include <iostream>

int main()
{
    using namespace torchfea::api;
    auto controller = FEAController::load_model("example/models/beam.tfea", {"cpu"});
    controller.solve();
    const auto result = controller.get_solver().get_result("bend");
    if (!result.get_info().m_converged)
    {
        return 1;
    }
    std::cout << result.get_gc().numel() << '\n';
}
```

## 模块与生命周期

| 头文件 | 功能 |
| --- | --- |
| `torchfea/tensor.hpp` | [张量、自动微分与 ATen 交换](../tests/cpp_api/test_tensor.cpp) |
| `torchfea/materials.hpp`、`part.hpp`、`placement.hpp`、`loads.hpp`、`definition.hpp` | 材料、零件、实例、约束、载荷、工况与装配定义 |
| `torchfea/controller.hpp`、`solver.hpp`、`assembly.hpp`、`components.hpp` | 控制器、静力求解器、结果和运行时组件 |
| `torchfea/sensitivity.hpp` | [设计映射、目标回调、雅可比矩阵和指定列的梯度](../tests/cpp_api/test_sensitivity.cpp) |
| `torchfea/cad.hpp`、`inp.hpp`、`sparse_solver.hpp` | CAD、网格、INP 和稀疏求解 |

- 控制器、模型定义、结果和张量等拥有句柄的对象可以移动，析构时自动释放。调用 `get()` 仅借用底层指针。
- `get_definition()`、`get_solver()` 和 `get_assembly()` 返回借用视图。保持控制器存活，替换求解器或重新初始化装配后，重新取得相应视图。可用 `get_definition().clone()` 获取独立可编辑的定义。
- 灵敏度回调中的模型、状态和装配视图仅在回调期间有效。C++ 回调异常在 C 函数返回后重新抛出。使用 `StaticSensitivityAnalyzer::is_available()` 查询库是否启用了灵敏度模块。
- C 接口返回错误时抛出 `torchfea::api::Error`，通过 `status()` 读取原始状态码。静力步收敛情况另用 `result.get_info().m_converged` 判断。
- 直接操作 `to_aten()` 或 `from_aten()` 交换的原生对象时，调用方必须使用与动态库匹配的 LibTorch 版本及 C++ ABI。
