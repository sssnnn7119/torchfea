# TorchFEA

[English](README.md) · **简体中文**

**基于 LibTorch 的可微三维静力有限元求解器** · C++20 · C99 · Python · CPU / CUDA

TorchFEA 计算结构的位移、反力和应力及其对设计变量的导数。[软体执行器算例](example/python/pressure_test.py)以两个压力工况下的末端平衡转角之差为目标，采用伴随法计算该目标对初始节点坐标和材料参数的梯度。

[快速上手](#快速上手) · [计算形状梯度](#计算形状梯度) · [从源码构建](#从源码构建) · [示例](#示例) · [使用说明书](docs/README.md) · [类与方法](docs/reference/README.md)

## 主要功能

| 任务                   | TorchFEA 提供的能力                                                  | 相关示例与接口                                    |
| ---------------------- | -------------------------------------------------------------------- | ------------------------------------------------- |
| 分析大变形结构         | 线弹性与超弹性实体、随动压力、体力、集中力和力矩                     | [受压板](example/python/surface_test.py)          |
| 分析装配体             | 同一零件的多个实例、参考点、刚性耦合、弹簧、关节、接触和自接触       | [接触算例](example/python/contact_test.py)        |
| 比较多条加载路径       | 独立根工况、分支续算、按根工况指定初值、CPU 与 CUDA 多线程调度       | [多工况压力算例](example/python/pressure_test.py) |
| 做形状和材料优化       | 对节点坐标、材料参数等张量求伴随灵敏度，计算载荷 Jacobian 及其灵敏度 | [Python 灵敏度接口](docs/design/PYTHON.md#灵敏度) |
| 在已有程序中嵌入求解器 | Python 通过 ctypes 与 PyTorch 交换张量，C 和 C++ 可链接共享库        | [C API](docs/design/CAPI.md)                      |

当前内核面向三维实体静力分析。可以读取 Abaqus INP 中的零件或装配定义，也可以直接用代码建模。导入后由调用方配置求解器和工况，支持的关键字及导出限制见 [INP 转换](docs/design/INP.md)。

## 快速上手

### 从命令行运行模型

[命令行求解器](docs/design/cli/README.zh-CN.md) 从同一个 `.tfea` 文件读取装配定义和求解器工况树，为每个收敛工况生成 `.tres`。运行时需要外部提供匹配的 LibTorch。完成[源码构建](#从源码构建)后，在仓库根目录运行[两步加载梁模型](example/models/beam.tfea)。

以下示例使用 Linux x86-64 和 LibTorch 2.9.1，请将 `solver` 设为 `build/native/bin/` 中实际生成的文件路径。

```sh
solver=build/native/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o results --export vtu
```

在 `results/summary.json` 查看收敛状态，用 ParaView 打开 `results/bend.vtu` 查看结果。

### 获取源码

以下命令使用 `develop` 分支的源码和配套示例。已有本地仓库时，直接在仓库根目录执行安装命令。使用 C 或 C++ 的开发者可以跳到 [CMake 构建](#从源码构建)。

```sh
git clone --branch develop https://github.com/sssnnn7119/torchfea.git
cd torchfea
```

### 安装 Python 包

建议在独立的 Python 3.12 环境中操作。源码安装会编译 C++ 内核，需要支持 C++20 的编译器和 C 编译器。Windows 可使用 Visual Studio 2022 的开发者终端。

```sh
python -m pip install "setuptools>=64" wheel "cmake>=3.20" "numpy>=2" "torch==2.9.1"
python -m pip install --no-build-isolation -e .
python -c "import torch, torchfea; print(torch.__version__, torchfea.__file__)"
```

安装时使用当前环境中 PyTorch 自带的 LibTorch。如果已有匹配的 CPU 或 CUDA 版 PyTorch，可以直接沿用。修改 Python 代码后可直接运行，修改 C++ 后需要重新执行第二条命令并重启 Python 进程。

### 受压板静力分析（CPU）

```sh
python example/python/surface_test.py
```

[C3D8 板模型](example/models/surface_c3d8.inp)一端固定，指定曲面承受压力。实例 `Part-2` 的节点 X 向位移最大值（`Part-2 max Ux`）约为 **20.18**，位移单位与模型的长度单位一致。

结果保存在 `build/example/output/surface_test/`。要查看变形和位移云图，可选装 PyVista。

```sh
python -m pip install pyvista
python example/python/view_result.py build/example/output/surface_test/surface.tfea
```

查看器会读取模型旁的 `surface_displacements.csv`。在命令末尾加上 `build/surface.png` 可以直接保存图片。

## 计算形状梯度

下面只取上例中的受压板，计算**受压面节点的平均 X 向位移对所有原始节点坐标的导数**。两段 Python 代码在同一进程中依次运行。

### 1. 定义模型并求平衡

`PartDefinition` 保存网格和材料，`AssemblyDefinition` 负责放置实例并指定约束和载荷的作用对象。压力大小放在 `WorkCondition` 中，因此同一个模型可以用不同压力重复求解。

```python
import torchfea as fe

part = fe.FeaInp.from_inp("example/models/surface_c3d8.inp").to_part("Part-2")
assembly = fe.AssemblyDefinition()
assembly.add_part(part, "plate")
assembly.add_instance(fe.InstanceDefinition("plate"), "plate-1")
assembly.add_boundary(fe.boundarys.BoundaryConditionDefinition("plate-1", "fix"))
assembly.add_load(fe.loads.PressureDefinition("plate-1", "surfacepressure"), "pressure")

controller = fe.FEAController(assembly)
step = fe.WorkCondition("bend", {"pressure": fe.loads.PressureParameters(0.0005)})
controller.solver.add_step(step)
result = controller.solve()[0]
print(result.converged, result.backend)
```

`result.converged` 为真表示工况在目标载荷下达到平衡。灵敏度分析使用收敛工况的结果。

### 2. 指定设计变量和目标函数

灵敏度分析器接收装配定义和已收敛的结果。`apply_design` 在临时定义中为求解时的节点坐标连接计算图。分析器在 CPU 上重建装配、分配自由度并施加结果中保存的工况。也可以从 `.tfea` 和 `.tres` 读取这两项输入，直接求导。

目标函数通过 `gc_to_rgc(state.gc)` 恢复包含受约束分量的完整位移，再按实例提取节点位移。

```python
def apply_design(definition, nodes):
    definition.get_part("plate").parameters = fe.PartParameters(nodes)


def objective(states):
    state = states["bend"]
    assembly = state.apply()
    start, end = assembly.get_rgc_slice("plate-1")
    u = assembly.gc_to_rgc(state.gc)[start:end].reshape(-1, 3)
    return u[part.node_sets["surfacepressure"], 0].mean()


analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])
gradient = analyzer.get_sensitivity(
    "bend", part.parameters.nodes, apply_design, objective
)
print(gradient.shape)
```

该模型输出 `torch.Size([3813, 3])`。每行对应一个原始节点，三列依次对应 X、Y、Z 坐标。例如，`gradient[i, 2]` 是受压面平均 X 向位移对第 `i` 个节点初始 Z 坐标的偏导数。求解器在收敛状态上建立伴随方程，无需为每个坐标单独扰动再求解。

多工况目标可在同一个回调里读取多个状态。若目标还依赖载荷 Jacobian，使用 `get_jacobian_sensitivity()`。推导与实现见[设计变量与伴随灵敏度](docs/design/ARCHITECTURE.md#6-设计变量与伴随灵敏度)。

<a id="build"></a>

## 从源码构建

希望调试内核、运行 C/C++ 示例或给外部程序提供 SDK 时，直接使用 CMake。以下命令从仓库根目录执行。

### 环境与依赖

| 依赖        | 要求                                                                                       |
| ----------- | ------------------------------------------------------------------------------------------ |
| 工具链      | CMake ≥ 3.20、C99、C++20。可用 GCC、Clang 或 MSVC                                          |
| LibTorch    | 可从当前 Python 环境的 PyTorch 获取，也可单独提供 SDK。Python 绑定固定使用 PyTorch 2.9.1   |
| Python 绑定 | Python ≥ 3.12、NumPy ≥ 2。使用原生接口时可关闭 Python 打包                                 |
| 仓库内依赖  | [Eigen、ckdtree、libzip、zlib](thirdparty/README.md) 随源码构建                            |
| 稀疏直接法  | x86 优先使用 MKL PARDISO，运行库不可用时回退到 Eigen SparseLU。其他架构使用 Eigen SparseLU |

[CI 配置](.github/workflows/release.yml) 覆盖 Linux 和 Windows 的 x86-64、ARM64，以及 macOS 的 Apple Silicon。

### 编译和测试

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

| 构建目标                            | 产物与用途                                                                                                                            | 对应开关，默认开启         |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| `torchfea_kernel`                   | C++ 静态库，原生头文件在 [src/include](src/include)                                                                                   | 始终构建                   |
| `torchfea_sensitivity`              | [静力灵敏度模块](modules/sensitivity)，链接内核，支持独立读取的求解结果                                                               | 始终构建                   |
| `torchfea_topology`                 | [拓扑建模模组](docs/design/TOPOLOGY.md)，支持逐高斯点材料权重和 FSkew 空单元惩罚 · [示例](modules/topology/example/topology_test.cpp) | `TORCHFEA_ENABLE_TOPOLOGY` |
| `torchfea_cli`                      | `bin/` 下的[命令行求解器](docs/design/cli/README.zh-CN.md)                                                                            | `TORCHFEA_BUILD_CLI`       |
| `torchfea_capi`                     | C99 共享库和 [torchfea.h](include/torchfea.h)                                                                                         | `TORCHFEA_BUILD_CAPI`      |
| `torchfea_python`                   | 含动态库和类型提示的 Python 包，依赖 C API                                                                                            | `TORCHFEA_BUILD_PYTHON`    |
| `surface_test`、`surface_test_c` 等 | 原生 C++ 和 C 示例                                                                                                                    | `TORCHFEA_BUILD_EXAMPLES`  |
| `test_*`                            | 内核与接口回归测试                                                                                                                    | `BUILD_TESTING`            |

只需某个目标时，可用 `cmake --build build/native --config Release --target torchfea_capi --parallel 4`。使用 CMake 生成的 Python 包时，把 `build/native/python` 加入 `PYTHONPATH` 即可，无需再次安装。

### 在外部 C 或 C++ 工程中使用

先安装一次 C API。之后修改调用程序时，只需重新编译调用程序。

```sh
cmake --install build/native --config Release --prefix ./build/native/sdk
```

在调用方的 CMake 工程中链接导入目标，配置时将 `CMAKE_PREFIX_PATH` 指向上述 SDK 的绝对路径。

```cmake
find_package(TorchFEA CONFIG REQUIRED)
add_executable(my_analysis main.cpp)
target_link_libraries(my_analysis PRIVATE TorchFEA::capi)
```

调用方在源文件中包含 `<torchfea.h>`。SDK 提供共享库、头文件和 CMake 配置。构建和运行调用程序时，还需确保系统能找到匹配的 LibTorch 动态库。在 Linux 上使用 PyTorch 自带的 LibTorch 时，可先设置库搜索路径。

```sh
export LD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

其他平台的配置见 [SDK 安装与库搜索路径](docs/design/CAPI.md#构建与安装)。

## 示例

除悬臂梁外，下列算例均提供 [Python](example/python)、[C++](example/kernel) 和 [C99](example/c) 三种写法，共用 [INP 模型](example/models)。C++ 可执行文件与脚本同名，C 版本追加 `_c`。

| 算例                                                     | 计算内容                                         | 默认设备           |
| -------------------------------------------------------- | ------------------------------------------------ | ------------------ |
| [surface_test](example/python/surface_test.py)           | C3D8 四边形面上的压力与板变形                    | CPU                |
| [cantilever_beam](example/python/cantilever_beam.py)     | 从 CAD 创建钢梁、自动升阶、施加端部集中力        | CPU                |
| [element_test](example/python/element_test.py)           | 比较六种实体单元在相同体力下的响应               | CPU                |
| [contact_test](example/python/contact_test.py)           | 充气执行器与旋转放置的实体接触                   | CPU                |
| [self_contact_test](example/python/self_contact_test.py) | 充气执行器的四组曲面自接触                       | CPU                |
| [pressure_test](example/python/pressure_test.py)         | 两步加压，计算转角增量对节点坐标和材料参数的导数 | 一个 CUDA 工作线程 |

在仓库根目录运行原生示例，分别指定输入、输出目录和设备。Visual Studio 等多配置生成器通常将可执行文件放在 `build/native/Release/` 下。

```sh
build/native/surface_test example/models/surface_c3d8.inp build/cpp-surface cpu
build/native/surface_test_c example/models/surface_c3d8.inp build/c-surface cpu
```

### 从 CAD 创建悬臂梁

安装独立的 [torchfea_cad](https://github.com/sssnnn7119/torchfea_cad) 后即可从几何开始，无需准备 INP。以下命令假设配套的 CAD 源码与 TorchFEA 目录相邻。

```sh
python -m pip install -e ../torchfea_cad
python example/python/cantilever_beam.py
```

该示例用 Gmsh 剖分一根 100 × 10 × 10 mm 的钢梁，TorchFEA 将 C3D4 自动升阶为 C3D10。左端固定，右端截面耦合到中心参考点，沿负 Z 方向施加 100 N。自由端位移约为 **−0.1903 mm**。建模步骤见[悬臂梁说明](docs/design/PYTHON.md#从-cad-创建悬臂梁)。

### 多工况与 CUDA

压力算例包含 20,723 个节点和 94,240 个 C3D4 单元。每条路径先加载至 0.04 kPa，再从该平衡状态加载至 0.06 kPa。第一条路径的目标为参考点 `RP1` 绕 Y 轴的平衡转角增量 `J = Ry(0.06 kPa) − Ry(0.04 kPa)`。一次 [`get_sensitivity()` 调用](docs/guide/sensitivity.md#两工况转角增量对节点坐标和材料参数的导数)计算 `J` 对全部初始节点坐标及 `NeoHookean` 材料初始剪切模量 `mu`、体积模量 `kappa` 的导数。

第三个命令行参数指定计算设备。以下命令在 CPU 上执行两个加载步。

```sh
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/pressure-cpu cpu
```

Python 示例默认使用一个 CUDA 工作线程。C 和 C++ 示例默认运行四条路径，使用两个 CPU 和两个 CUDA 工作线程。可先运行 `python -c "import torch; print(torch.cuda.is_available())"` 检查环境。CUDA 可用于张量计算、装配和共轭梯度求解，直接法分解在 CPU 上执行。

`solver.add_step(step)` 创建独立根工况。`solver.add_step(step, parent="preload")` 创建子工况，继承 `preload` 的平衡解。调用 `controller.solver.set_initial_guess({"preload": initial_gc})` 为根工况 `preload` 指定初值，其余根工况从零位移开始。后续 `controller.solve()` 沿用同一配置，按工况注册顺序返回结果。`controller.solver.set_initial_guess({})` 清空初值。

### 查看与复用结果

示例默认写入 `build/example/output/<示例名>/`，可通过命令行指定其他目录。

| 文件                                     | 内容与读取方式                                                                                 |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `.tfea`                                  | 装配定义、求解选项、工况树和各工况的完整载荷参数。用 `fe.load_model(path, devices="cpu")` 读取 |
| `.tres`                                  | 单个收敛工况的载荷、广义坐标和求解信息。用 `fe.solver.StaticResult.load(path)` 读取            |
| `*_displacements.csv`                    | 节点参考坐标和三向位移，供 [view_result.py](example/python/view_result.py) 使用                |
| `pressure_preload.tres`、`pressure.tres` | 第一条路径在 0.04 kPa 和 0.06 kPa 下的收敛结果。`pressure_displacements.csv` 记录末步节点位移  |
| `pressure_sensitivity.csv`               | `J` 对每个节点初始坐标的导数，列名为 `dJ_dx`、`dJ_dy`、`dJ_dz`                                 |
| `pressure_material_sensitivity.csv`      | `C3D4` 单元块的 `material_0` 参数值及对应导数 `dJ_dmu`、`dJ_dkappa`                            |
| `.log`                                   | 迭代残差、载荷步和求解耗时，多线程时还记录工况、线程和设备                                     |

模型与结果分别保存。存档不包含自动微分图、运行时缓存或刚度矩阵分解。加载模型后调用 `initialize()` 准备运行时数据，或直接调用 `solve()` 重新求解。

## 支持范围

-   **实体与曲面**　C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，以及 T3、T6、Q4、Q8。自动提取只出现一次的面组成 `part_extern`，支持查询面拓扑和三角网格。
-   **材料**　LinearElastic、NeoHookean、NeoHookeanLnJ、MooneyRivlin、Yeoh、Gent、ArrudaBoyce、Ogden。可按单元分区赋材，也可叠加材料响应。导出 INP 时需满足[材料映射限制](docs/design/INP.md#材料与单元)。
-   **后处理**　完整坐标力和刚度、积分点坐标与权重、形函数、变形梯度、应变能密度和第一类 Piola 应力。

## 构建排查

| 现象                               | 检查方法                                                                                                                                                        |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 找错 PyTorch 或找不到 LibTorch     | 核对 CMake 的 `Using PyTorch from` 输出。用 `-DPython3_EXECUTABLE=...` 或 `-DTorch_DIR=.../share/cmake/Torch` 指定来源                                          |
| Python 找不到共享库或缺少符号      | 用 `python -c "import torchfea; print(torchfea.__file__)"` 核对包路径。检查 `TORCHFEA_LIBRARY` 是否指向同一份源码生成的共享库                                   |
| x86 上使用了 SparseLU              | 运行 `python -c "import torchfea as fe; print(fe.solver.SparseSolver.pardiso_diagnostic())"`。原生程序可在启动前将 `PYPARDISO_MKL_RT` 设为 MKL 运行库的绝对路径 |
| Windows 调试版链接失败             | 使用 Release 版 PyTorch 时选 `RelWithDebInfo` 或 `Release`。Debug 配置需要匹配的 Debug LibTorch                                                                 |
| VS Code 更换 Python 后仍链接旧环境 | 运行 `Python: Select Interpreter`，然后运行 `CMake: Delete Cache and Reconfigure`，再构建目标                                                                   |

## 文档

[使用说明书](docs/README.md) · [整体流程](docs/guide/workflow.md) · [设计资料](docs/design/README.md) · [命令行求解器](docs/design/cli/README.zh-CN.md) · [求解器构建与依赖](docs/design/cli/BUILD.md)

[Python 接口](docs/design/PYTHON.md) · [C API](docs/design/CAPI.md) · [INP 转换](docs/design/INP.md) · [内核架构](docs/design/ARCHITECTURE.md) · [编码规范](docs/design/CODING_RULES.md)

Developed by Zenan Song
