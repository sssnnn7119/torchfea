# 旧版 TorchFEA 模型转换

[说明书目录](../README.md) · [命令行求解器](cli.md) · [模型与结果文件](io.md) · [兼容模块源码](../../modules/compat/)

`torchfea_compat` 读取重构前 Python 和 C++ 保存的模型 `.npz`，生成含装配定义、求解选项和全部载荷参数的控制器。旧载荷值对应名为 `legacy` 的根工况。省略设备时，求解器使用一个 CPU 工作线程。

构建开关 `TORCHFEA_ENABLE_COMPAT` 默认开启。设为 `OFF` 时，命令行和内核跳过转换模块，C 动态库仍保留导入函数，调用时返回 `TORCHFEA_RUNTIME_ERROR`。Python 调用会抛出 `RuntimeError`，提示重新启用该开关。完成转换后，原生模型可由常规构建直接读取。

## 命令行

在仓库根目录使用[命令行指南](cli.md)中设置的 `solver`，以下命令转换随附的[测试模型](../../modules/compat/tests/hash-model.npz)。

```sh
mkdir -p build/example/compat
"$solver" --convert modules/compat/tests/hash-model.npz build/example/compat/legacy.tfea
"$solver" build/example/compat/legacy.tfea --info
"$solver" build/example/compat/legacy.tfea --check
"$solver" build/example/compat/legacy.tfea -o build/example/compat/results
```

`--convert INPUT OUTPUT` 按内容识别旧存档，目标文件建议使用 `.tfea` 后缀。目标路径已有文件时返回退出码 `4`。转换后用 `--info` 查看 `legacy` 工况，用 `--check` 检查网格、自由度和载荷。

## Python 接口

```python
from pathlib import Path

import torchfea as fe

old = Path("modules/compat/tests/hash-model.npz")
model = fe.compat.load_legacy_model(old, devices=["cpu", "cpu"])
assert model.solver.get_step_names() == ["legacy"]
destination = Path("build/example/compat/converted.tfea")
destination.parent.mkdir(parents=True, exist_ok=True)
model.save_model(destination)

restored = fe.load_model(destination)
result = restored.solve()[0]
print(result.name, result.converged)
```

`devices` 可以传入单个设备名、`torch.device` 或设备列表。列表中每项对应一个工作线程。

## C 接口

调用方链接 `TorchFEA::capi`。导入成功后，控制器由调用方释放。

```c
#include "torchfea.h"

torchfea_status convert_model(const char *input, const char *output)
{
    torchfea_handle_fea_controller *model = NULL;
    torchfea_status status = torchfea_function_Compat_load_legacy_model(input, NULL, 0, &model);
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_FEAController_save_model(model, output);
        torchfea_destroy_FEAController(model);
    }
    return status;
}
```

## C++ 接口

调用方链接 `torchfea_compat`，通过 `compat/legacy_model.h` 引入接口。

```cpp
#include "compat/legacy_model.h"

auto model = torchfea::compat::load_legacy_model("old.npz", {torch::kCPU});
model->save_model("build/model.tfea");
```

`initialize()` 构造 CPU 装配并分配自由度，`solve()` 自动完成求解准备。

## 数据映射

旧模型在 `data.npy` 中保存一棵控制器对象树。[读取器](../../modules/compat/numpy_archive.cpp)检查 `model_hash.npy` 是否存在，只解析数据所需的 NumPy 构造和容器操作，跳过 `source_code.npy`。旧哈希仅用于识别文件结构，不用于验证内容或关联结果。

| 旧数据                                          | 转换结果                                                                                                 |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Part、节点集、六种 C3D 实体单元、材料和材料分区 | 保留已存网格、连接顺序、名称和分区。已升阶的网格沿用现有中间节点                                         |
| 曲面的单元标签和 Abaqus 局部面号                | 按原单元块顺序和块内行序解析标签，保留零起始面号                                                         |
| 材料场                                          | 将旧版 `value[q, e]` 写入新版 `value[e, q]`。线弹性逐单元向量补为 `[e, 1]`。积分点编号和对应数值保持一致 |
| 实例、参考点、耦合、边界和载荷                  | 保留有效配置。整数形式保存的连续输入转成双精度浮点数                                                     |
| 载荷对象的数值                                  | 汇总为一个名为 `legacy` 的根工况，保留载荷名称                                                           |
| 静力求解器                                      | 迁移迭代上限、容差、步长和增量控制。缺省项使用当前默认值                                                 |

转换范围是静力有限元模型。CAD、运行时缓存、旧求解结果、显式停用的实例和载荷等对象，以及当前定义中没有对应字段的独立单元集、原始单元标签和质量密度留在源文件中。外表面按普通命名曲面保留。遇到无法映射的材料、单元或载荷类型时，转换器报错并指出类型。

## 验证

```sh
cmake --build build/vscode --target test_compat test_compat_capi torchfea_python torchfea_cli
ctest --test-dir build/vscode -R '^compat' --output-on-failure
```

[兼容模块测试目录](../../modules/compat/tests/)下两份旧版 C++ 存档分别覆盖带原始单元标签的 Mooney–Rivlin 压力模型和带参考点耦合的线弹性模型。C 和 Python 测试检查设备列表和工况，Python 测试还会在构建目录保存、重载并求解转换后的模型。用 NumPy 构造的 `fields.npz` 另行检查跨块曲面、逐积分点材料场、材料分区和整数参考点坐标。
