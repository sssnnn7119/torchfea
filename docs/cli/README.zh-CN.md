# TorchFEA 命令行求解器

[English](README.md) · **简体中文**

用一个 `.tfea` 文件执行静力分析，按工况生成 `.tres`，可选导出 ParaView 网格。CLI 只生成一个可执行文件。运行时使用外部 LibTorch SDK 或 PyTorch 环境中的匹配动态库，MKL 可选。详见[构建与运行依赖](BUILD.md)。

## 第一次运行

在 Linux 或 macOS 上，构建到 `build/native` 后，在仓库根目录运行以下命令。

文件名格式为 `torchfea-<项目版本>-<平台>-<架构>-torch<LibTorch版本>`，Windows 追加 `.exe`。以下示例使用 x86-64 和 LibTorch 2.9.1，请按实际构建结果修改 `solver`。

```sh
solver=build/native/bin/torchfea-2.0.0-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --info
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o results --export vtu
```

在 Windows 上使用 Visual Studio 构建后，将 LibTorch 的 DLL 目录加入 `PATH`，在仓库根目录打开 PowerShell 运行以下命令。

```powershell
$solver = ".\build\native\bin\Release\torchfea-2.0.0-windows-x86_64-torch2.9.1.exe"
& $solver example\models\beam.tfea --info
& $solver example\models\beam.tfea --check
& $solver example\models\beam.tfea -o results --export vtu
```

梁模型有 10 个 C3D8 单元和 44 个节点。`bend` 从 `preload` 的平衡解继续加载。打开 `results/summary.json`，检查两个工况是否都为 `converged`。在 ParaView 中打开 `results/bend.vtu`，用 **Warp By Vector** 选择 `Displacement`，可放大变形显示比例。Z 向位移最小值约为 `−0.004640`，单位与模型一致。

使用 `--version` 可查看编译时使用的 LibTorch 版本。跨机器运行时请匹配版本、CPU 或 CUDA 构建以及 C++ ABI。

## 命令行选项

```text
<executable> MODEL.tfea [options]
<executable> --convert INPUT OUTPUT
```

| 选项                                  | 作用                                                                                                                           |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `--convert old.npz new.tfea`          | 将[旧版 Python 或 C++ 模型](../../modules/compat/README.md)另存为新文件，完成后退出。需启用 `TORCHFEA_ENABLE_COMPAT`，默认开启 |
| `--info`                              | 显示升阶前的存档网格、工况的父子关系和求解设置。无需初始化计算设备                                                             |
| `--check`                             | 在 CPU 上准备网格、编号自由度，并依次施加工况载荷。此模式跳过求解迭代和收敛性检查                                              |
| `-d, --devices cpu cpu cuda:0 cuda:0` | 覆盖存档的工作线程列表，每个设备条目对应一个工作线程。CUDA 需要相应构建和可用显卡                                              |
| `--device cpu`                        | 只用一个 CPU 工作线程。可用于运行原本指定 CUDA 的存档                                                                          |
| `-o, --output DIR`                    | 指定输出目录。默认情况下 `path/model.tfea` 写入 `path/model/`。再次计算请选一个新目录                                          |
| `--log FILE`                          | 追加写入指定日志。默认在输出目录写入 `model.log`                                                                               |
| `--export vtu`                        | 为每个有已接受状态的工况导出网格                                                                                               |
| `--verbose` / `--quiet`               | 显示详细迭代记录或关闭常规进度。底层库警告和错误仍可能写入标准错误流                                                           |
| `-h, --help` / `--version`            | 查看用法或版本                                                                                                                 |

多线程求解仍按照存档中的求解树调度。工作线程数和张量计算内部的 CPU 线程数是两个独立设置。若存档引用不可用的显卡，可用 `--device cpu`。x86 主机自动从当前 Conda 环境查找 MKL，也可通过 `PYPARDISO_MKL_RT` 指定运行库路径。找不到 MKL 时，直接法使用 Eigen SparseLU。

## 读取结果

-   `summary.json` 记录输入路径、程序版本、求解秒数及按注册顺序排列的工况。各项包括原名、父工况、状态、加载系数、设备、后端及输出文件相对路径。跨平台不安全的工况名或重名会自动改用 `step-2.tres` 等唯一文件名，请按摘要取文件。
-   `.tres` 保存单个工况的目标载荷、最后接受的广义坐标和收敛状态。重建时请保留对应的 `.tfea`。跳过的工况没有广义坐标。
-   `.vtu` 按实例写入装配后的参考网格与节点位移 `Displacement`。单元场 `FirstPiolaStress` 和 `GreenLagrangeStrain` 分别是第一类 Piola 应力、Green–Lagrange 应变，均按参考体积积分权重平均，以全局坐标系下的九个行优先分量存储。部分加载的工况只显示最后接受的状态，跳过的工况没有网格文件。
-   `.log` 保存迭代明细，并行计算时带有工况、工作线程和设备标识。

| 退出码 | 含义                                                    |
| ------ | ------------------------------------------------------- |
| 0      | 操作成功。对于求解，所有工况均收敛                      |
| 1      | 模型、计算设备或求解异常                                |
| 2      | 命令行参数有误                                          |
| 3      | 部分工况未完成或被跳过，使用结果前请检查 `summary.json` |
| 4      | 输出文件冲突或写入失败，可能已有部分文件写出            |

加载系数表示从父工况到当前目标的增量完成比例。父工况未收敛时跳过其子工况，其他独立分支仍可以完成。批处理时先检查进程退出码，避免误读上一次运行的摘要。
