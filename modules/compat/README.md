# 旧版 TorchFEA 模型转换

`torchfea_compat` 读取重构前 Python 和 C++ 保存的模型 `.npz`，生成当前内核的 `FEAController`。控制器包含名为 `legacy` 的根工况，可直接编辑或求解。省略设备时使用一个 CPU 工作线程。

`save_model()` 生成一个 `.tfea` 文件。`definition` 保存装配定义，`solver` 保存求解选项、`legacy` 根工况和该工况的全部载荷参数。

构建开关 `TORCHFEA_ENABLE_COMPAT` 默认开启。设为 `OFF` 时，命令行和内核跳过转换模块，C 动态库仍保留导入函数，调用时返回 `TORCHFEA_RUNTIME_ERROR`。Python 对应调用会抛出 `RuntimeError`，提示重新启用该开关。

## Python 接口

```python
import torchfea as fe

model = fe.compat.load_legacy_model("old.npz", devices=["cpu", "cpu"])
model.save_model("build/model.tfea")

restored = fe.load_model("build/model.tfea")
result = restored.solve()[0]
print(result.name, result.converged)
```

`devices` 可以传入单个设备名、`torch.device` 或设备列表。列表中每项对应一个工作线程。`fe.load_model()` 恢复模型和工况，可直接调用 `solve()`。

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

## 命令行

转换功能集成在 [TorchFEA 命令行求解器](../../docs/design/cli/README.zh-CN.md) 中。在仓库根目录使用已配置的构建目录，以下以 Linux 单配置构建为例。请按实际构建结果设置 `solver`。

```sh
cmake --build build/vscode --target torchfea_cli
solver=build/vscode/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" --convert old.npz build/model.tfea
"$solver" build/model.tfea --check
"$solver" build/model.tfea -o build/example/legacy
```

`--convert INPUT OUTPUT` 按内容识别旧存档，将模型和工况写入指定的单个文件。建议使用 `.tfea` 后缀。目标路径已有文件时返回退出码 `4`。转换后用 `--info` 查看 `legacy` 工况，用 `--check` 检查网格、自由度和载荷。

## C++ 接口

调用方链接 `torchfea_compat`，通过 `compat/legacy_model.h` 引入接口。

```cpp
#include "compat/legacy_model.h"

auto model = torchfea::compat::load_legacy_model("old.npz", {torch::kCPU});
model->save_model("build/model.tfea");
```

`initialize()` 构造 CPU 装配并分配自由度，`solve()` 自动完成求解准备。

## 数据映射

旧模型在 `data.npy` 中保存一棵控制器对象树。读取器检查 `model_hash.npy` 是否存在，只解析数据所需的 NumPy 构造和容器操作，跳过 `source_code.npy`。旧哈希仅用于识别文件结构，不用于验证内容或关联结果。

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

`tests/` 下两份旧版 C++ 存档分别覆盖带原始单元标签的 Mooney–Rivlin 压力模型和带参考点耦合的线弹性模型。C 和 Python 测试检查设备列表和工况，Python 测试还会在构建目录保存、重载并求解转换后的模型。用 NumPy 构造的 `fields.npz` 另行检查跨块曲面、逐积分点材料场、材料分区和整数参考点坐标。
