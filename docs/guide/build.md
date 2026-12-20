# 源码构建与运行依赖

[说明书目录](../README.md) · [命令行求解器](cli.md) · [C API 与 SDK](c-api.md) · [Python 增量开发](interfaces.md#本地动态库与增量开发) · [English](build.en.md)

希望调试内核、运行 C/C++ 示例或给外部程序提供 SDK 时，直接使用 CMake。以下命令从仓库根目录执行。

## 环境与依赖

| 依赖        | 要求                                                                                       |
| ----------- | ------------------------------------------------------------------------------------------ |
| 工具链      | CMake ≥ 3.20、C99、C++20。可用 GCC、Clang 或 MSVC                                          |
| LibTorch    | 可从当前 Python 环境的 PyTorch 获取，也可单独提供 SDK。Python 绑定固定使用 PyTorch 2.9.1   |
| Python 绑定 | Python ≥ 3.12、NumPy ≥ 2。使用原生接口时可关闭 Python 打包                                 |
| Gmsh 4.15 | pip 在 Linux x86-64、Windows x64 和 macOS 上自动安装。其他平台及原生程序见 [CAD 运行依赖](cad.md)。 |
| 仓库内依赖  | [Eigen、ckdtree、libzip、zlib](../../thirdparty/README.md) 随源码构建                      |
| 稀疏直接法  | x86 优先使用 MKL PARDISO，运行库不可用时回退到 Eigen SparseLU。其他架构使用 Eigen SparseLU |

[CI 配置](../../.github/workflows/release.yml) 覆盖 Linux 和 Windows 的 x86-64、ARM64，以及 macOS 的 Apple Silicon。

## 编译和测试

激活装有 PyTorch 的环境后执行以下命令。若机器上装有多个 Python，可在配置命令中追加 `-DPython3_EXECUTABLE=/path/to/python`。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel 4
ctest --test-dir build/native -C Release --output-on-failure
```

使用独立 LibTorch SDK 时，将第一条命令替换为以下配置。切换 SDK、Python 环境或编译器时请使用新的构建目录。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch -DTORCHFEA_BUILD_PYTHON=OFF
```

| 构建目标                            | 产物与用途                                                                                                                                    | 对应开关，默认开启         |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| `torchfea_kernel`                   | C++ 静态库，原生头文件在 [src/include](../../src/include)                                                                                     | 始终构建                   |
| `torchfea_sensitivity`              | [静力灵敏度模块](../../modules/sensitivity)，链接内核，支持独立读取的求解结果                                                                 | `TORCHFEA_ENABLE_SENSITIVITY` |
| `torchfea_topology`                 | [拓扑建模模组](materials.md#拓扑优化组件)，支持逐高斯点材料权重和 FSkew 空单元惩罚 · [示例](../../modules/topology/example/topology_test.cpp) | `TORCHFEA_ENABLE_TOPOLOGY` |
| `torchfea_cad` | [CAD 建模与网格划分](cad.md)，通过 Gmsh 创建零件 | `TORCHFEA_ENABLE_CAD` |
| `torchfea_compat`                   | 为命令行和 C 接口提供[旧模型转换](compat.md)                                                                                                  | `TORCHFEA_ENABLE_COMPAT`   |
| `torchfea_cli`                      | `bin/` 下的[命令行求解器](cli.md)                                                                                                             | `TORCHFEA_BUILD_CLI`       |
| `torchfea_capi`                     | C99 共享库和 [torchfea.h](../../include/torchfea.h)                                                                                           | `TORCHFEA_BUILD_CAPI`      |
| `torchfea_python`                   | 含动态库和类型提示的 Python 包，依赖 C API                                                                                                    | `TORCHFEA_BUILD_PYTHON`    |
| `surface_test`、`surface_test_c` 等 | 原生 C++ 和 C 示例                                                                                                                            | `TORCHFEA_BUILD_EXAMPLES`  |
| `test_*`                            | 内核与接口回归测试                                                                                                                            | `BUILD_TESTING`            |

使用 `-DTORCHFEA_ENABLE_SENSITIVITY=OFF` 可关闭静力灵敏度、载荷 Jacobian 及其灵敏度计算。静力求解、模型与结果存取仍可使用。Python 可通过 `torchfea.sensitivity.is_available()` 查询当前动态库是否支持灵敏度分析。

配置时传入 `-DTORCHFEA_ENABLE_CAD=OFF` 可跳过 CAD 模组的编译。C API 保留函数入口，调用 CAD 时会提示如何启用。此开关不改变 Python 包的默认安装依赖。

只需某个目标时，可用 `cmake --build build/native --config Release --target torchfea_capi --parallel 4`。使用 CMake 生成的 Python 包时，把 `build/native/python` 加入 `PYTHONPATH` 即可，无需再次安装。

## 独立构建命令行求解器

以下配置构建命令行求解器及其依赖。使用独立 LibTorch SDK 时，在配置命令中追加 `-DCMAKE_PREFIX_PATH=/path/to/libtorch`。

```sh
cmake -S . -B build/cli -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_CAPI=OFF -DTORCHFEA_BUILD_PYTHON=OFF -DTORCHFEA_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build build/cli --config Release --target torchfea_cli --parallel 4
cmake --install build/cli --config Release --component cli --prefix build/install
```

`cli` 安装组件将可执行文件写入 `build/install/bin/`。文件名包含项目版本、平台、架构和 LibTorch 版本。Linux 与 Windows 的调用示例见[命令行求解器](cli.md)。

## 外部 C 和 C++ 工程

外部 C++20 工程可使用[纯头文件接口](../cpp_api.md)并链接 `TorchFEA::cpp`。

[安装 SDK 并链接共享库](c-api.md#构建与安装)介绍头文件、共享库、CMake 导入目标和安装路径。Python 绑定加载同一份共享库，开发环境的选择顺序见[动态库查找](interfaces.md#本地动态库与增量开发)。

## 外部运行库

**LibTorch 必需，MKL 可选。** CMake 在构建时从选定的 Python 环境或独立 SDK 找到 LibTorch。Linux 和 macOS 的构建目录通常已记录本机的库路径。复制或安装单个可执行文件后，目标机器的动态加载器需要在程序启动前找到匹配的库。仅激活 Conda 不保证 LibTorch 已经在加载器的搜索路径中。

若使用 PyTorch 自带的 LibTorch，在匹配的 Python 环境里运行对应命令。

```sh
# Linux
export LD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# macOS
export DYLD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

```powershell
# Windows PowerShell
$torchLib = python -c "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')"
$env:PATH = "$torchLib;$env:PATH"
```

使用独立 SDK 时，直接把其动态库目录加入对应的搜索路径即可，无需 Python。请使用与编译时相同的 LibTorch 版本、CPU 或 CUDA 构建及 C++ ABI。版本不匹配可能导致未定义符号或运行中崩溃。切换运行库时建议使用新构建目录重新编译。使用 `--version` 查看编译时使用的版本。

在 x86 平台，程序启动后会从 `CONDA_PREFIX` 等位置查找 MKL。可用 `PYPARDISO_MKL_RT` 明确指定 MKL 运行库的完整路径。通过 `summary.json` 的 `backend` 字段确认实际求解后端。

## 回归测试

在启用 `BUILD_TESTING` 的完整构建目录中运行以下命令。

```sh
ctest --test-dir build/native -C Release -R "^cli" --output-on-failure
```

`cli_version` 验证程序启动和版本输出。CMake 找到 Python 解释器时，`cli` 使用 [check_solver.py](../../tests/cli/check_solver.py) 检查单文件模型加载、工况路径选择、根工况初始位移、JSON、VTU、未收敛与跳过工况的状态及文件输出、错误退出码。CTest 通过 `archive` 测试生成 `model.tfea`。启用 Python 绑定时还会读回 `.tres`，与直接求解的 GC 对照，并验证共用父工况的多分支求解和跨模型热启动。

## 构建排查

| 现象                               | 检查方法                                                                                                                                                        |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 找错 PyTorch 或找不到 LibTorch     | 核对 CMake 的 `Using PyTorch from` 输出。用 `-DPython3_EXECUTABLE=...` 或 `-DTorch_DIR=.../share/cmake/Torch` 指定来源                                          |
| Python 找不到共享库或缺少符号      | 用 `python -c "import torchfea; print(torchfea.__file__)"` 核对包路径。检查 `TORCHFEA_LIBRARY` 是否指向同一份源码生成的共享库                                   |
| x86 上使用了 SparseLU              | 运行 `python -c "import torchfea as fe; print(fe.solver.SparseSolver.pardiso_diagnostic())"`。原生程序可在启动前将 `PYPARDISO_MKL_RT` 设为 MKL 运行库的绝对路径 |
| Windows 调试版链接失败             | 使用 Release 版 PyTorch 时选 `RelWithDebInfo` 或 `Release`。Debug 配置需要匹配的 Debug LibTorch                                                                 |
| VS Code 更换 Python 后仍链接旧环境 | 运行 `Python: Select Interpreter`，然后运行 `CMake: Delete Cache and Reconfigure`，再构建目标                                                                   |
