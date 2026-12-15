# 命令行求解器的构建与运行依赖

[使用指南](README.zh-CN.md) · [English guide](README.md) · [说明书目录](../../README.md)

## 构建目标

`torchfea_cli` 默认开启，直接链接 `torchfea_kernel`。命令行程序支持独立构建。仅编译其他产品时可设置 `-DTORCHFEA_BUILD_CLI=OFF`。

默认构建还会链接 `torchfea_compat`，在同一可执行文件中提供 `--convert` [旧模型转换功能](../../../modules/compat/README.md)，将模型和工况写入同一个 `.tfea` 文件。设置 `-DTORCHFEA_ENABLE_COMPAT=OFF` 可关闭该功能。

文件名格式为 `torchfea-<项目版本>-<平台>-<架构>-torch<LibTorch版本>`。项目版本取自 `pyproject.toml`，LibTorch 版本取自本次构建选择的 SDK 或 PyTorch。以下示例使用 TorchFEA 2.0.1、x86-64 和 LibTorch 2.9.1，请按实际构建结果替换文件名。

在仓库根目录执行以下命令。工具链要求和 LibTorch 查找规则见[源码构建](../../../README.zh-CN.md#从源码构建)。建议用 Release 构建，激活对应 PyTorch 的环境，或者使用 `-DCMAKE_PREFIX_PATH=/path/to/libtorch` 指定独立 SDK。

```sh
cmake -S . -B build/cli -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_CAPI=OFF -DTORCHFEA_BUILD_PYTHON=OFF -DTORCHFEA_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build build/cli --config Release --target torchfea_cli --parallel 4
build/cli/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1 example/models/beam.tfea -o build/example/beam --export vtu
```

Visual Studio 多配置构建下对应 `build\cli\bin\Release\torchfea-2.0.1-windows-x86_64-torch2.9.1.exe`。若在 Windows 构建目录运行，需要将 LibTorch 的 DLL 目录加入 `PATH`。使用 CUDA 版 LibTorch 编译时可以在运行命令中指定 CUDA 工作线程。

```sh
cmake --install build/cli --config Release --component cli --prefix build/install
```

`cli` 组件仅将带版本号的可执行文件安装到 `bin/`。使用默认完整构建目录时，将以上命令中的 `build/cli` 换为 `build/native`。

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

`cli_version` 验证程序启动和版本输出。CMake 找到 Python 解释器时，`cli` 使用 [check_solver.py](../../../tests/cli/check_solver.py) 检查单文件模型加载、工况求解、JSON、VTU、未收敛与跳过工况的状态及文件输出、错误退出码。CTest 通过 `archive` 测试生成 `model.tfea`。启用 Python 绑定时还会读回 `.tres`，与直接求解的 GC 对照。

仓库中的 [beam.tfea](../../../example/models/beam.tfea) 包含梁模型和两步加载工况。安装 TorchFEA Python 包后，运行 [create_beam.py](../../../example/python/create_beam.py) 可生成 `build/beam.tfea`。

```sh
python example/python/create_beam.py build/beam.tfea
```
