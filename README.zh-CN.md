# TorchFEA

[English](README.md) · **简体中文**

**基于 LibTorch 的可微三维静力有限元求解器** · C++20 · C99 · Python · CPU / CUDA

TorchFEA 计算结构的位移、反力和应力及其对设计变量的导数。[软体执行器算例](example/python/pressure_test.py)以两个压力工况下的末端平衡转角之差为目标，采用伴随法计算该目标对初始节点坐标和材料参数的梯度。

[快速上手](#快速上手) · [计算形状梯度](#计算形状梯度) · [从源码构建](docs/guide/build.md) · [示例](#示例) · [使用说明书](docs/README.md) · [类与方法](docs/reference/README.md)

## 主要功能

| 任务                   | TorchFEA 提供的能力                                                  | 相关示例与接口                                    |
| ---------------------- | -------------------------------------------------------------------- | ------------------------------------------------- |
| 分析大变形结构         | 线弹性与超弹性实体、随动压力、体力、集中力和力矩                     | [受压板](example/python/surface_test.py)          |
| 分析装配体             | 同一零件的多个实例、参考点、刚性耦合、弹簧、关节、接触和自接触       | [接触算例](example/python/contact_test.py)        |
| 比较多条加载路径       | 独立根工况、分支续算、按根工况指定初值、CPU 与 CUDA 多线程调度       | [多工况压力算例](example/python/pressure_test.py) |
| 做形状和材料优化       | 对节点坐标、材料参数等张量求伴随灵敏度，计算载荷 Jacobian 及其灵敏度 | [Python 灵敏度接口](docs/guide/sensitivity.md)    |
| 在已有程序中嵌入求解器 | Python 通过 ctypes 与 PyTorch 交换张量，C 和 C++ 可链接共享库        | [C++20](docs/cpp_api.md) · [C API](docs/guide/c-api.md)                      |

当前内核面向三维实体静力分析。可以读取 Abaqus INP 中的零件或装配定义，也可以直接用代码建模。导入后由调用方配置求解器和工况，支持的关键字及导出限制见 [INP 转换](docs/guide/inp.md)。

## 快速上手

### 从命令行运行模型

[构建命令行求解器](docs/guide/build.md)后，在仓库根目录运行[两步加载梁模型](example/models/beam.tfea)。请按实际构建结果替换可执行文件名。

```sh
build/native/bin/torchfea-2.0.2-linux-x86_64-torch2.9.1 example/models/beam.tfea -o build/example/beam --export vtu
```

在 `build/example/beam/summary.json` 查看收敛状态，用 ParaView 打开同目录下的 `bend.vtu`。[命令行指南](docs/guide/cli.md)介绍模型检查、[工况选择与初始位移](docs/guide/cli.md#工况选择与初始位移)、设备配置和退出码。

### 获取源码

以下命令使用 `develop` 分支的源码和配套示例。已有本地仓库时，直接在仓库根目录执行安装命令。使用 C 或 C++ 的开发者可以跳到 [CMake 构建](docs/guide/build.md)。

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

安装时使用当前环境中 PyTorch 自带的 LibTorch。如果已有匹配的 CPU 或 CUDA 版 PyTorch，可以直接沿用。可编辑安装直接读取 Python 源码。修改 C++ 后可[增量编译动态库](docs/guide/interfaces.md#本地动态库与增量开发)，再重启 Python 进程。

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

多工况目标可在同一个回调里读取多个状态。若目标还依赖载荷 Jacobian，使用 `get_jacobian_sensitivity()`。推导与实现见[设计变量与伴随灵敏度](docs/design/sensitivity.md)。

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

安装 TorchFEA 时，pip 会在 Linux x86-64、Windows x64 和 macOS 上自动安装 Gmsh 4.15。Linux 和 Windows ARM64 用户使用 CAD 时，需通过 `TORCHFEA_GMSH_LIBRARY` 指定本机动态库。详见 [CAD 建模与三角边界](docs/guide/cad.md)。

```sh
python -m pip install -e .
python example/python/cantilever_beam.py
```

该示例用 Gmsh 剖分一根 100 × 10 × 10 mm 的钢梁，TorchFEA 将 C3D4 自动升阶为 C3D10。左端固定，右端截面耦合到中心参考点，沿负 Z 方向施加 100 N。自由端位移约为 **−0.1903 mm**。建模步骤见[悬臂梁源码](example/python/cantilever_beam.py)。

`CADHistory.mesh(order=2)` 生成带升阶设置的零件定义，原始 C3D4 单元块接收材料，装配初始化时补齐边中点。模型、位移和日志保存在 `build/example/output/cantilever_beam/`。运行 `python example/python/view_result.py build/example/output/cantilever_beam/cantilever.tfea` 查看位移场。

### 多工况与 CUDA

压力算例计算两工况转角增量对节点坐标和两个材料模量的导数。设计变量排列和结果列见[多工况灵敏度](docs/guide/sensitivity.md#两工况转角增量对节点坐标和材料参数的导数)。

第三个命令行参数指定计算设备。以下命令在 CPU 上执行两个加载步。

```sh
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/pressure-cpu cpu
```

Python 示例默认使用一个 CUDA 工作线程。C 和 C++ 示例默认运行四条路径，使用两个 CPU 和两个 CUDA 工作线程。可先运行 `python -c "import torch; print(torch.cuda.is_available())"` 检查环境。CUDA 可用于张量计算、装配和共轭梯度求解，直接法分解在 CPU 上执行。

各算例默认在 `build/example/output/<示例名>/` 下写入模型、工况结果、位移表和日志。[模型与结果文件](docs/guide/io.md)说明存档加载与平衡状态恢复。

## 支持范围

-   **实体与曲面**　C3D4、C3D6、C3D8、C3D10、C3D15、C3D20，以及 T3、T6、Q4、Q8。自动提取只出现一次的面组成 `part_extern`，支持查询面拓扑和三角网格。
-   **材料**　LinearElastic、NeoHookean、NeoHookeanLnJ、MooneyRivlin、Yeoh、Gent、ArrudaBoyce、Ogden。可按单元分区赋材，也可叠加材料响应。导出 INP 时需满足[材料映射限制](docs/guide/inp.md#材料与单元)。
-   **后处理**　完整坐标力和刚度、积分点坐标与权重、形函数、变形梯度、应变能密度和第一类 Piola 应力。

## 文档

[构建与依赖](docs/guide/build.md) · [命令行](docs/guide/cli.md) · [编程接口](docs/guide/interfaces.md) · [内核架构](docs/design/architecture.md) · [编码规范](docs/design/coding-rules.md)

Developed by Zenan Song
