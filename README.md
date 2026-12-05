# TorchFEA

TorchFEA 的 C++ 内核使用 LibTorch 批量计算 C3D4 单元和三角形压力面的解析残差与切线矩阵，在 Linux 和 Windows 的 x86-64 构建中默认使用 Intel oneMKL PARDISO 求解静力平衡。Newton 更新和压力梯度的伴随求解都使用实对称不定矩阵的 LDLᵀ 分解。当前版本支持单部件、单实例、C3D4、可压缩 Neo-Hookean 材料、三角形表面压力、固定节点以及节点与六自由度参考点的有限转动耦合。坐标、位移和求解使用 CPU float64。

## 构建原生算例

需要支持 C++20 的编译器、CMake 3.22+、LibTorch 和 libzip 开发包。原生 CMake 和 Python 源码构建默认使用仓库自带的 Eigen 3.4.1 头文件（见 [thirdparty/eigen](thirdparty/eigen/README.torchfea.md)）。默认启用 PARDISO 的平台还需要 Intel oneMKL 开发包（含 `MKLConfig.cmake`）。默认构建的交互算例还依赖 VTK 的 OpenGL 和交互模块。在仓库根目录执行：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build --config Release --parallel
./build/pressure_benchmark
```

CMake 通过 oneMKL 的官方配置链接 LP64 接口。oneMKL 安装在自定义位置时，可设置环境变量 `MKLROOT` 指向其安装前缀，或传入 `-DMKL_DIR=/path/to/lib/cmake/mkl`。其他架构及 macOS 默认使用 Eigen SimplicialLDLT，也可以通过 `-DTORCHFEA_USE_PARDISO=OFF` 显式选择该后端。

如果使用 Python 环境已有的 Torch，可以将配置命令中的 LibTorch 路径参数替换为 `-DTORCHFEA_TORCH_ROOT="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"`。此时 Torch 部分链接 torch_cpu 和 c10，无需 nvcc。要使用自行安装的 Eigen，可在 CMake 配置时传入 `-DEIGEN_INCLUDE_DIR=/path/containing/Eigen`。

算例读取 [C3D4.inp](examples/models/C3D4.inp)，设置 0.06 压力、底面固定及顶部刚性耦合。默认将迭代日志、含源码快照的模型和结果写入 `outputs/pressure/`，随后依次显示变形外表面和初始实体网格。自动化运行可以选择：

```sh
./build/pressure_benchmark --headless --output /tmp/pressure
```

图形版支持 `--render`，会离屏渲染这两个视图并将 PNG 写到输出目录。无 VTK 的机器可配置 `-DTORCHFEA_VIEWER=OFF`，并使用 `--headless`。原生程序通过 [torchfea.h](include/torchfea.h) 调用 C99 ABI，同一接口适用于 C、C++ 和其他 FFI 调用方。运行时需提供与构建匹配的 LibTorch、libzip 及其依赖。启用 PARDISO 的动态链接构建还需要对应的 oneMKL 运行库和线程运行库，原生 SDK 和 Python wheel 遵循同一要求。

## Python 绑定

从仓库运行 `uv sync` 可创建开发环境，也可以用 `python -m pip install .` 安装。Eigen 头文件随源码包分发。wheel 中已编译的内核无需在运行时加载 Eigen。Linux / Windows x86-64 源码构建还会安装配套的 oneMKL 开发包与运行库。本机需要 C++20 编译器、CMake 和 libzip 开发包。独立 CMake 构建仍按上面的原生 SDK 步骤配置。本地测试还可通过环境变量 `TORCHFEA_LIBRARY` 指定已构建的动态库，并设置 `PYTHONPATH=python`。

使用 uv 时，在仓库根目录执行 `uv run python examples/pressure_test/pressure_gradient.py` 可运行完整的 C3D4 算例，输出位移分量的均方值及其对压力的导数。[Python 算例源码](examples/pressure_test/pressure_gradient.py)

```python
import torch
from torchfea import FEAController

model = FEAController.from_inp("examples/models/C3D4.inp")
model.fix_nodes("final_model", "surface_0_Bottom")
reference = model.add_reference_point([0, 0, 80])
model.couple("final_model", "surface_0_Head", reference)
model.add_pressure("final_model", "surface_1_All", 0.06)

pressure = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
displacement = model.solve(pressure)
displacement.square().sum().backward()
print(pressure.grad)
```

Python 的一阶压力梯度与 C 接口的 `torchfea_pressure_vjp` 共用平衡态伴随实现。多项压力按添加顺序传入。原生模型 NPZ 包含原始 INP、分析设置及源码，支持 `FEAController.load_model()`。结果 NPZ 中的 `GC` 是约化自由度，`displacement` 形状为 `[节点数, 3]`。这些原生归档使用独立于旧 Python 对象序列化的数据格式。

## 代码组织

- `include/torchfea.h` 是安装给调用方的唯一头文件，`src/torchfea.cpp` 实现 C ABI 的状态码、所有权和缓冲区约定。
- `src/include/` 存放内核的私有声明，`src/kernel/` 以相同相对路径和文件名存放实现。内部模块沿用旧 Python 包的分工。
- `model/elements/dimension3/` 放实体单元，`model/elements/materials/` 放本构，`model/loads/`、`model/boundarys/` 和 `model/constraints/` 分别管理载荷、边界和约束。
- `model/assembly/` 负责能量、切线装配和自由度约化，`solver/static/` 负责 Newton 迭代、静力结果与伴随，`solver/sparse_solver` 封装稀疏直接求解。
- `python/torchfea/` 管理 ctypes 绑定、模型句柄以及 PyTorch 反向传播。
- `examples/pressure_test/` 包含 C++ 压力算例和 Python 压力梯度算例，`tests/` 包含小型非连续编号网格、归档往返和有限差分梯度回归。

代码规范沿用 [cpgeo 编码规范原文](docs/CODING_RULES.md)。其中的曲面重建和网格拓扑算法描述属于 cpgeo，TorchFEA 的数值模块见 [内核模块说明](docs/cpp_kernel.md)。
