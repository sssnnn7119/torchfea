# TorchFEA 命令行求解器

[English](README.md) · **简体中文**

求解器直接读取一个 `.tfea` 文件。`definition` 保存装配定义，`solver` 保存求解选项、完整工况树和每个工况的全部载荷参数。每个收敛工况生成一份 `.tres`，可选导出 ParaView 网格。

运行时使用外部 LibTorch SDK 或 PyTorch 环境中的匹配动态库，MKL 可选。详见[构建与运行依赖](BUILD.md)。

## 悬臂梁两步加载算例

在 Linux 或 macOS 上，构建到 `build/native` 后，在仓库根目录运行以下命令。

文件名格式为 `torchfea-<项目版本>-<平台>-<架构>-torch<LibTorch版本>`，Windows 追加 `.exe`。以下示例使用 x86-64 和 LibTorch 2.9.1，请按实际构建结果修改 `solver`。

```sh
solver=build/native/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --info
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o build/example/beam --export vtu
```

在 Windows 上使用 Visual Studio 构建后，将 LibTorch 的 DLL 目录加入 `PATH`，在仓库根目录打开 PowerShell 运行以下命令。

```powershell
$solver = ".\build\native\bin\Release\torchfea-2.0.1-windows-x86_64-torch2.9.1.exe"
& $solver example\models\beam.tfea --info
& $solver example\models\beam.tfea --check
& $solver example\models\beam.tfea -o build\example\beam --export vtu
```

[梁模型](../../../example/models/beam.tfea)有 10 个 C3D8 单元、44 个节点和两个工况。`bend` 从 `preload` 的平衡解继续加载。`build/example/beam/summary.json` 中两个工况的状态均为 `converged`。在 ParaView 中打开 `build/example/beam/bend.vtu`，用 **Warp By Vector** 选择 `Displacement`，可放大变形显示比例。Z 向位移最小值约为 `−0.004640`，单位与模型一致。

使用 `--version` 可查看编译时使用的 LibTorch 版本。跨机器运行时请匹配版本、CPU 或 CUDA 构建以及 C++ ABI。

## 命令行选项

```text
<executable> MODEL.tfea [options]
<executable> --convert INPUT OUTPUT
```

| 选项                                  | 作用                                                                                                                     |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `--convert old.npz new.tfea`          | 将[旧版模型](../../../modules/compat/README.md)转换为含载荷参数的 `new.tfea`。构建开关 `TORCHFEA_ENABLE_COMPAT` 默认开启 |
| `--info`                              | 显示升阶前的网格、求解设置、各工况及其父工况                                                                             |
| `--check`                             | 在 CPU 上准备网格、分配自由度并依次施加各工况载荷                                                                        |
| `-d, --devices cpu cpu cuda:0 cuda:0` | 覆盖存档的工作线程列表，每个设备条目对应一个工作线程。CUDA 需要相应构建和可用显卡                                        |
| `--device cpu`                        | 只用一个 CPU 工作线程。可用于运行原本指定 CUDA 的存档                                                                    |
| `-o, --output DIR`                    | 指定输出目录。默认情况下 `path/model.tfea` 写入 `path/model/`。再次计算请选一个新目录                                    |
| `--log FILE`                          | 追加写入指定日志。默认在输出目录写入 `model.log`                                                                         |
| `--export vtu`                        | 为每个收敛工况导出网格                                                                                                   |
| `--verbose` / `--quiet`               | 显示详细迭代记录或关闭常规进度。底层库警告和错误仍可能写入标准错误流                                                     |
| `-h, --help` / `--version`            | 查看用法或版本                                                                                                           |

多线程求解按工况树调度。工作线程数和张量计算内部的 CPU 线程数分别配置。`--device cpu` 可覆盖模型中的显卡设置。x86 主机从当前 Conda 环境查找 MKL，也可通过 `PYPARDISO_MKL_RT` 指定运行库路径。直接法优先使用 MKL，备用后端为 Eigen SparseLU。

## 读取结果

-   `summary.json` 记录模型路径、程序版本、求解秒数和按输入顺序排列的工况。每个工况列出 `name`、`parent`、`converged` 和 `status`。状态取 `converged`、`not_converged` 或 `skipped`。收敛工况另列设备、后端及输出文件相对路径。文件名冲突或含特殊字符时使用 `step-2.tres` 等唯一名称，请按摘要取文件。
-   每个 `.tres` 保存模型哈希、目标工况、平衡位移、后端和设备。仅收敛工况生成 `.tres` 和可选的 `.vtu`。
-   `.vtu` 按实例写入装配后的参考网格与节点位移 `Displacement`。单元场 `FirstPiolaStress` 和 `GreenLagrangeStrain` 分别是第一类 Piola 应力、Green–Lagrange 应变，均按参考体积积分权重平均，以全局坐标系下的九个行优先分量存储。
-   `.log` 保存迭代明细，并行计算时带有工况、工作线程和设备标识。

| 退出码 | 含义                                                    |
| ------ | ------------------------------------------------------- |
| 0      | 操作成功。对于求解，所有工况均收敛                      |
| 1      | 输入文件、计算设备或求解异常                            |
| 2      | 命令行参数错误，或模型、工况中的类型名匹配失败          |
| 3      | 存在未收敛或跳过的工况，使用结果前请检查 `summary.json` |
| 4      | 输出文件冲突或写入失败，可能已有部分文件写出            |

`converged` 为真表示该工况在目标载荷下达到平衡。父工况未收敛时跳过全部后代，其他独立分支继续计算。批处理时先检查进程退出码，再读取本次摘要。
