# TorchFEA

TorchFEA 的 C++ 内核支持多部件、多实例的静力平衡、显式中心差分和隐式 Newmark 动力学计算。INP 可导入 C3D4、C3D6、C3D8、C3D10、C3D15、C3D20 实体单元，可压缩 Neo-Hookean 与 Saint Venant–Kirchhoff 材料，以及 T3、T6、Q4、Q8 面压力。载荷支持表面压力、均布体力、参考点集中力和力矩。单元和压力切线采用解析导数。节点和参考点可按自由度施加约束，节点与参考点可进行有限转动耦合。静力平衡支持 CPU 和 CUDA，使用 float64，Linux 和 Windows x86-64 默认使用 oneMKL PARDISO。Python 也可直接构造单元、曲面和材料，调用 LibTorch 计算积分点场、质量矩阵、能量、应力和切线。

## 构建原生算例

需要 C 编译器、支持 C++20 的编译器、CMake 3.22+、LibTorch 和 zlib 开发包。原生 CMake 和 Python 源码构建默认使用仓库自带的 [Eigen 3.4.1 头文件](thirdparty/eigen/README.torchfea.md)，并静态链接 [libzip 1.12.1](thirdparty/libzip/README.torchfea.md)。默认启用 PARDISO 的平台还需要 Intel oneMKL 开发包（含 `MKLConfig.cmake`）。默认构建的交互算例还依赖 VTK 的 OpenGL 和交互模块。在仓库根目录执行：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build --config Release --parallel
./build/pressure_benchmark
```

CMake 通过 oneMKL 的官方配置链接 LP64 接口。oneMKL 安装在自定义位置时，可设置环境变量 `MKLROOT` 指向其安装前缀，或传入 `-DMKL_DIR=/path/to/lib/cmake/mkl`。其他架构及 macOS 默认使用 Eigen SimplicialLDLT，也可以通过 `-DTORCHFEA_USE_PARDISO=OFF` 显式选择该后端。

如果使用 Python 环境已有的 Torch，可以将配置命令中的 LibTorch 路径参数替换为 `-DTORCHFEA_TORCH_ROOT="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"`。此时 Torch 部分链接 torch_cpu 和 c10，无需 nvcc。要使用自行安装的 Eigen，可在 CMake 配置时传入 `-DEIGEN_INCLUDE_DIR=/path/containing/Eigen`。

算例读取 [C3D4.inp](examples/models/C3D4.inp)，设置 0.06 压力、底面固定及顶部刚性耦合。默认将迭代日志、含源码快照的模型和结果写入 `outputs/pressure/`，随后依次显示变形外表面和初始实体网格。自动化运行可以选择：

```sh
./build/pressure_benchmark --device cuda --headless --output /tmp/pressure
```

两个压力算例默认选择 CUDA，使用 CPU 时传入 `--device cpu`，指定显卡时传入 `--device cuda:1`。其他模型的静力求解器默认使用 CPU。Python 通过 `StaticImplicitSolver(device="cuda")` 选择设备，其他语言通过 `torchfea_static_solver_set_device(model, "cuda")` 设置。CUDA 运行需要 NVIDIA 驱动和带 CUDA 的 LibTorch，独立 C++ 程序从运行库搜索路径加载 Linux 的 `libtorch_cuda.so` 或 Windows 的 `torch_cuda.dll`。

CUDA 模式在显卡上计算单元和压力的能量、解析残差、切线与节点稀疏组装。约束矩阵的约化在 CPU 上完成。Newton 步按旧版判据在 CUDA CG 与 CPU 稀疏直接求解之间切换，伴随方程使用 CPU 直接分解，残差对设计变量的导数沿同一条 LibTorch 计算图反传。C ABI 通过主机缓冲区交换数据。Python 侧的模型、压力和设计变量均使用 CPU 张量。即使选择 `device="cuda"`，`result.GC`、`result.displacement`、载荷雅可比和伴随灵敏度也都在 CPU；设计映射和目标函数回调直接操作 CPU 张量。

图形版支持 `--render`，会离屏渲染这两个视图并将 PNG 写到输出目录。无 VTK 的机器可配置 `-DTORCHFEA_VIEWER=OFF`，并使用 `--headless`。原生程序通过 [torchfea.h](include/torchfea.h) 调用 C99 ABI，同一接口适用于 C、C++ 和其他 FFI 调用方。运行时需提供与构建匹配的 LibTorch 和 zlib。启用 PARDISO 的动态链接构建还需要对应的 oneMKL 运行库和线程运行库，原生 SDK 和 Python wheel 遵循同一要求。

内置 libzip 支持 NPZ 使用的 Store 和 Deflate 压缩方式。如需系统 libzip 提供的其他压缩方式，可传入 `-DTORCHFEA_USE_SYSTEM_LIBZIP=ON`。动态链接系统 libzip 时也需提供其运行库。

### macOS（Apple Silicon）

使用 Xcode 命令行工具中的 Apple Clang 编译，使用 `uv` 安装锁定的 Python 依赖。PyTorch wheel 自带 LibTorch 的头文件和动态库，可以直接用于原生构建。zlib 由 macOS SDK 提供。在仓库根目录执行以下命令。

```sh
brew install cmake
CMAKE_ARGS="-DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++" uv sync --locked

torch_root="$(uv run --no-sync python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')"
cmake -S . -B build/macos-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DTORCHFEA_TORCH_ROOT="$torch_root" -DTORCHFEA_VIEWER=OFF
cmake --build build/macos-arm64 --parallel
ctest --test-dir build/macos-arm64 --output-on-failure
./build/macos-arm64/pressure_benchmark --device cpu --headless
```

`uv` 安装的 Python VTK wheel 可供 PyVista 使用。构建原生 C++ 查看器需另装 VTK 开发包，例如 `brew install vtk`，然后用 `-DTORCHFEA_VIEWER=ON` 重新配置。

## 求解日志

日志默认关闭。C 和 C++ 可用 `torchfea_logger_enable(TORCHFEA_LOG_INFO, "fea.log", TORCHFEA_LOG_DEBUG)` 配置日志。Python 沿用旧版接口，直接配置同一个 C++ 日志系统。

```python
import logging
import torchfea

logger = torchfea.enable_logging(
    level=logging.INFO, log_file="fea.log", file_log_level=logging.DEBUG
)
```

静力求解的 Newton 迭代表和动力求解的步进信息直接打印到标准输出，关闭 logging 后仍然可见。静力求解的 INFO 日志依次记录开始、迭代数与总耗时、最大残差和结束。DEBUG 为每个接受的 Newton 步记录步长、能量、能量变化、残差，以及组装（`Ktime`）、线性求解（`linear`）、线搜索（`search`）和整步（`step`）的耗时，单位为秒。达到迭代上限或停止载荷回退时会记录 WARNING。日志在标准错误和文件中分别按级别过滤，文件以追加模式写入。`torchfea.disable_logging()` 关闭日志并释放文件。

## Python 绑定

从仓库运行 `uv sync` 可创建开发环境，也可以用 `python -m pip install .` 安装。Eigen 头文件和 libzip 源码随源码包分发。源码构建需要 C 编译器、支持 C++20 的编译器、CMake 和 zlib 开发包。Linux / Windows x86-64 源码构建还会安装配套的 oneMKL 开发包与运行库。独立 CMake 构建仍按上面的原生 SDK 步骤配置。Python wheel 包含与独立 SDK 相同的动态库，以及通过 `ctypes` 调用它的 Python 包。导出的函数统一命名为 `torchfea_类名_方法名`，类名与方法名均使用 snake_case。本地测试还可通过环境变量 `TORCHFEA_LIBRARY` 指定已构建的动态库，并设置 `PYTHONPATH=python`。

使用 uv 时，在仓库根目录执行 `uv run python examples/pressure_test/pressure_gradient.py --device cuda` 可运行完整的 C3D4 算例，输出位移分量的均方值及其对压力的导数。[Python 算例源码](examples/pressure_test/pressure_gradient.py)

```python
import torch
import torchfea

fem = torchfea.FEA_INP()
fem.read_inp("examples/models/C3D4.inp")
fe = torchfea.from_inp(fem)
fe.solver = torchfea.solver.StaticImplicitSolver(tol_error=1e-8)
fe.assembly.add_boundary(
    torchfea.boundarys.Boundary_Condition("final_model", "surface_0_Bottom")
)
head = fe.assembly.add_reference_point(torchfea.ReferencePoint([0, 0, 80]))
fe.assembly.add_constraint(
    torchfea.constraints.Couple("final_model", "surface_0_Head", head)
)
pressure = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
fe.assembly.add_load(
    torchfea.loads.Pressure("final_model", "surface_1_All", pressure), "pressure-1"
)
result = fe.solve()
result.displacement.square().mean().backward()
print(pressure.grad)
```

`fe.solve(GC0)` 的位置参数是初始广义坐标。载荷在构造时指定作用区域，用 `fe.assembly.add_load(...)` 注册。之后通过 `fe.assembly.get_load(name).parameters` 读取或修改载荷值。压力使用标量，体力密度、集中力和力矩使用三个分量。静力求解默认沿用旧版收敛判据，显式传入 `tolerance=` 时要求无穷范数残差达到该值。

`fe.solve()` 返回 `torchfea.solver.StaticResult`。用 `result.GC` 访问约化自由度，用 `result.displacement` 访问节点位移。压力算例沿用旧版的 `fe.solver.get_sensitivity(result, design_vars, apply_func, compute_objective_func)`。在 `apply_func` 中可以把设计变量赋给部件的 `nodes`、已注册的载荷值，或同时赋给两者。求解器计算目标对约化坐标和设计变量的偏导，求解 `K W = -∂J/∂GC`，再对 `WᵀR` 求设计导数。节点位移通过约束运动学关联到 `GC`。Python 只调用用户定义的设计映射和目标函数。它们生成的张量通过 C ABI 的张量句柄传入 LibTorch，C++ 在同一张计算图上计算目标偏导和残差功导数。对求解结果调用 PyTorch `backward()` 时，C++ 的平衡态反向节点使用同一套伴随求解。

`result.save(path)` 和 `torchfea.solver.StaticResult.load(path)` 保存和读取平衡态。用匹配的模型对读回的结果调用 `get_sensitivity` 时，求解器恢复当时的载荷，在已有平衡态重新分解刚度矩阵。`torchfea_static_solver_get_sensitivity` 是 C ABI 3 的通用入口，调用方提供目标偏导和残差功求导回调。更新旧的动态库时需要同步更新绑定并重新编译 C 调用方。需要用 `get_mesh()` 或 `show_all()` 可视化时，在 Python 环境中安装 PyVista。

## 代码组织

- `include/torchfea.h` 是安装给调用方的唯一头文件，`src/torchfea.cpp` 实现 C ABI 的状态码、所有权和缓冲区约定。
- `src/include/` 存放内核的私有声明，`src/kernel/` 以相同相对路径和文件名存放实现。内部模块沿用旧 Python 包的分工。
- `model/elements/dimension3/` 放实体单元，`model/elements/materials/` 放本构，`model/loads/`、`model/boundarys/` 和 `model/constraints/` 分别管理载荷、边界和约束。
- `model/assembly/` 负责能量、切线装配和自由度约化，`solver/static/` 负责 Newton 迭代、静力结果与伴随，`solver/sparse_solver` 封装稀疏直接求解。
- `python/torchfea/_native.py` 集中加载原生库，声明 ctypes 接口，并处理句柄、张量、回调和日志转发。`_binding.py` 负责可编辑模型的包装器身份和所有权，`_records.py` 将 Python 对象和数组交给原生归档。张量桥使用锁定版 PyTorch 的私有 `torch._C._aoti` 接口交换同一个 LibTorch 张量，保留稀疏布局和计算图。其他语言可以通过 DLPack 交换张量存储，并通过 C ABI 的伴随接口使用求解导数。
- `examples/pressure_test/` 包含 C++ 压力算例和 Python 压力梯度算例，`tests/` 包含小型非连续编号网格、归档往返和有限差分梯度回归。

代码规范沿用 [cpgeo 编码规范原文](docs/CODING_RULES.md)。其中的曲面重建和网格拓扑算法描述属于 cpgeo，TorchFEA 的数值模块见 [内核模块说明](docs/cpp_kernel.md)。
