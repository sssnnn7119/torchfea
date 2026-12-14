# 旧版 TorchFEA 模型转换

`torchfea_compat` 读取重构前 Python 和 C++ 保存的模型 `.npz`，生成当前内核的 `FEAController`。转换模块单向依赖 `torchfea_kernel`。构建开关 `TORCHFEA_ENABLE_COMPAT` 默认开启，设为 `OFF` 可排除整个模块。

## 命令行

转换功能集成在 [TorchFEA 命令行求解器](../../docs/cli/README.zh-CN.md) 中。在仓库根目录使用已配置的构建目录，以下以 Linux 单配置构建为例。请按实际构建结果设置 `solver`。

```sh
cmake --build build/vscode --target torchfea_cli
solver=build/vscode/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" --convert old.npz build/model.tfea
"$solver" build/model.tfea --check
```

`--convert` 单独执行转换，输出路径指向一个新文件。建议使用 `.tfea` 后缀，转换器按内容识别输入格式。转换后可用 `--info` 查看工况，或用 `--check` 检查网格、自由度和载荷。

## C++ 接口

调用方链接 `torchfea_compat`，通过 `compat/legacy_model.h` 引入接口。

```cpp
#include "compat/legacy_model.h"

auto model = torchfea::compat::load_legacy_model("old.npz", {torch::kCPU});
model->save_model("build/model.tfea");
```

`load_legacy_model()` 返回可编辑的控制器。省略设备时使用一个 CPU 工作线程。需要准备运行态时调用 `initialize()`，需要求解时调用 `solve()`。

## 数据映射

旧模型在 `data.npy` 中保存一棵控制器对象树。读取器检查 `model_hash.npy` 是否存在，只解析数据所需的 NumPy 构造和容器操作，跳过 `source_code.npy`。旧哈希仅用于识别文件结构，不用于验证内容或关联结果。

| 旧数据 | 转换结果 |
| --- | --- |
| Part、节点集、六种 C3D 实体单元、材料和材料分区 | 保留已存网格、连接顺序、名称和分区。已升阶的网格沿用现有中间节点 |
| 曲面的单元标签和 Abaqus 局部面号 | 按原单元块顺序和块内行序解析标签，保留零起始面号 |
| 材料场 | 将旧版 `value[q, e]` 写入新版 `value[e, q]`。线弹性逐单元向量补为 `[e, 1]`。积分点编号和对应数值保持一致 |
| 实例、参考点、耦合、边界和载荷 | 保留有效配置。整数形式保存的连续输入转成双精度浮点数 |
| 载荷对象的数值 | 汇总为一个名为 `legacy` 的根工况，保留载荷名称 |
| 静力求解器 | 迁移迭代上限、容差、步长和增量控制。缺省项使用当前默认值 |

转换范围是静力有限元模型。CAD、运行时缓存、旧求解结果、显式停用的实例和载荷等对象，以及当前定义中没有对应字段的独立单元集、原始单元标签和质量密度留在源文件中。外表面按普通命名曲面保留。遇到无法映射的材料、单元或载荷类型时，转换器报错并指出类型。

## 验证

```sh
cmake --build build/vscode --target test_compat torchfea_cli
ctest --test-dir build/vscode -R '^compat' --output-on-failure
```

`tests/` 下两份旧版 C++ 存档分别覆盖带原始单元标签的 Mooney–Rivlin 压力模型和带参考点耦合的线弹性模型。测试将转换结果写入构建目录，使用当前内核重新加载并求解。用 NumPy 构造的 `fields.npz` 另行检查跨块曲面、逐积分点材料场、材料分区和整数参考点坐标。
