# 命令行求解器

[说明书目录](../README.md) · [构建与运行依赖](build.md) · [模型与结果](io.md) · [English](cli.en.md)

命令行程序读取 `.tfea` 中的装配定义和工况树，为每个收敛工况写入一份 `.tres`。可选的 VTU 文件包含网格、节点位移、应力和应变。

## 悬臂梁两步加载算例

在 Linux 或 macOS 上，构建到 `build/native` 后，在仓库根目录运行以下命令。

文件名格式为 `torchfea-<项目版本>-<平台>-<架构>-torch<LibTorch版本>`，Windows 追加 `.exe`。以下示例使用 x86-64 和 LibTorch 2.9.1，请按实际构建结果修改 `solver`。

```sh
solver=build/native/bin/torchfea-2.0.2-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --info
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o build/example/beam --export vtu
```

在 Windows 上使用 Visual Studio 构建后，将 LibTorch 的 DLL 目录加入 `PATH`，在仓库根目录打开 PowerShell 运行以下命令。

```powershell
$solver = ".\build\native\bin\Release\torchfea-2.0.2-windows-x86_64-torch2.9.1.exe"
& $solver example\models\beam.tfea --info
& $solver example\models\beam.tfea --check
& $solver example\models\beam.tfea -o build\example\beam --export vtu
```

[梁模型](../../example/models/beam.tfea)有 10 个 C3D8 单元、44 个节点和两个工况。`bend` 从 `preload` 的平衡解继续加载。`build/example/beam/summary.json` 中两个工况的状态均为 `converged`。在 ParaView 中打开 `build/example/beam/bend.vtu`，用 **Warp By Vector** 选择 `Displacement`，可放大变形显示比例。Z 向位移最小值约为 `−0.004640`，单位与模型一致。

使用 `--version` 可查看编译时使用的 LibTorch 版本。跨机器运行时请匹配版本、CPU 或 CUDA 构建以及 C++ ABI。

## 工况选择与初始位移

第一条命令仅求解 `preload`。第二条命令指定 `bend`，求解器自动纳入其父工况 `preload`，用已保存的位移作为 Newton 迭代初值重新求解 `preload`，再从新的平衡解开始求解 `bend`。

```sh
"$solver" example/models/beam.tfea --step preload -o build/example/beam-preload
"$solver" example/models/beam.tfea --step bend \
    --initial-guess preload build/example/beam-preload/preload.tres \
    -o build/example/beam-warm
```

-   默认求解完整工况树。重复使用 `--step NAME` 可指定多个目标工况。求解器保留各目标工况及其全部祖先，按存档中的注册顺序和依赖关系组织任务，公共工况只计算一次。结果文件和 `summary.json` 仅覆盖本次选中的工况及其祖先。
-   每个选中的根工况可用一次 `--initial-guess ROOT FILE` 指定初始位移。其余根工况从零位移开始，子工况继承父工况的收敛解。求解器仅使用 `.tres` 中的独立位移向量（GC）作为初值，加载路径和目标载荷由当前 `.tfea` 确定。
-   任意工况的收敛结果均可提供初值，模型哈希可以不同。求解器检查向量长度。跨模型使用时，请确认自由度编号顺序和物理含义一致。

两个选项仅用于求解，`--info` 和 `--check` 分别单独运行。工况名有误、为选定范围外的根工况或子工况指定初值、为同一根工况重复指定初值时，程序返回退出码 `2`。

## 命令行选项

```text
<executable> MODEL.tfea [options]
<executable> --convert INPUT OUTPUT
```

| 选项                                  | 作用                                                                                             |
| ------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `--convert old.npz new.tfea`          | 将[旧版模型](compat.md)转换为含载荷参数的 `new.tfea`。构建开关 `TORCHFEA_ENABLE_COMPAT` 默认开启 |
| `--info`                              | 显示升阶前的网格、求解设置、各工况及其父工况                                                     |
| `--check`                             | 在 CPU 上准备网格、分配自由度并依次施加各工况载荷                                                |
| `--step NAME`                         | 求解指定工况及其全部祖先，可重复指定多个目标工况                                                 |
| `--initial-guess ROOT FILE`           | 取 `.tres` 中的 GC 作为选定根工况的初值，可分别为多个根工况设置                                  |
| `-d, --devices cpu cpu cuda:0 cuda:0` | 覆盖存档的工作线程列表，每个设备条目对应一个工作线程。CUDA 需要相应构建和可用显卡                |
| `--device cpu`                        | 只用一个 CPU 工作线程。可用于运行原本指定 CUDA 的存档                                            |
| `-o, --output DIR`                    | 指定输出目录。默认情况下 `path/model.tfea` 写入 `path/model/`。再次计算请选一个新目录            |
| `--log FILE`                          | 追加写入指定日志。默认在输出目录写入 `model.log`                                                 |
| `--export vtu`                        | 为每个收敛工况导出网格                                                                           |
| `--verbose` / `--quiet`               | 显示详细迭代记录或关闭常规进度。底层库警告和错误仍可能写入标准错误流                             |
| `-h, --help` / `--version`            | 查看用法或版本                                                                                   |

`--devices cpu cpu cuda:0` 创建两个 CPU 工作线程和一个 GPU 工作线程。每次张量运算使用的 CPU 线程数单独配置。运行库查找和 MKL 路径配置见[外部运行库](build.md#外部运行库)。

## 读取结果

-   `summary.json` 记录模型路径、程序版本、求解秒数和按模型注册顺序排列的工况。每个工况列出 `name`、`parent`、`converged` 和 `status`。状态取 `converged`、`not_converged` 或 `skipped`。收敛工况另列设备、后端及输出文件相对路径。文件名冲突或含特殊字符时使用 `step-2.tres` 等唯一名称，请按摘要取文件。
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
