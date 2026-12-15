# 存档、旧模型与命令行 · 类与方法

[说明书目录](../README.md) · [全部类型](README.md) · [模块说明](../guide/io.md)

模型和结果共用归档读写器。求解选项由 [StaticOptions](solver.md#staticoptions) 读写，工况和参数由 [WorkCondition](loads.md#workcondition) 与 [LoadParameters](loads.md#loadparameters) 读写。旧模型入口在 compat 模块，命令行应用通过 cli::Arguments 接收用户选项。另见[各语言入口](../guide/interfaces.md)。

| 职责                       | 类型                                          |
| -------------------------- | --------------------------------------------- |
| 存档成员编码缓冲区         | [`archive::Writer`](archive.md#archivewriter) |
| 顺序读取存档成员的字节视图 | [`archive::Reader`](archive.md#archivereader) |
| 存档记录的嵌套深度         | [`archive::Record`](archive.md#archiverecord) |
| 旧存档字段访问             | [`compat::Record`](archive.md#compatrecord)   |
| 命令行解析结果             | [`cli::Arguments`](archive.md#cliarguments)   |

## 模型与结果

[`archive::save` 与 `archive::load`](../../src/include/serialization/archive.h) 以 ZIP 成员组织数据。`format` 标识文件类型和版本，`model_hash` 由装配定义的序列化内容计算。

| 文件                                                          | `format`                  | 其他成员                                                                                  |
| ------------------------------------------------------------- | ------------------------- | ----------------------------------------------------------------------------------------- |
| [模型 `.tfea`](../../src/kernel/controller.cpp)               | `TorchFEA.Model.4`        | `definition` 保存装配定义，`solver` 保存求解选项、工况顺序、父子关系及每步的全部载荷参数  |
| [单步结果 `.tres`](../../src/kernel/solver/static/result.cpp) | `TorchFEA.StaticResult.2` | `work_condition` 保存收敛工况，`gc` 保存独立位移向量，`status` 保存线性求解后端和执行设备 |

控制器发起求解后，求解器按注册顺序保留各步状态。只有收敛工况写入结果文件。读取 `.tres` 时，`StaticResult::load` 将 `m_converged` 设为 `true`。C 接口分别由 [`controller.cpp`](../../src/api/controller.cpp) 和 [`solver.cpp`](../../src/api/solver.cpp) 提供模型与结果的读写入口。

## 类型与成员

### archive::Writer

[C++ 声明](../../src/include/serialization/archive.h#L39)

-   值成员　`m_data`、`m_depth`

| 方法                                                                       | 作用                                         |
| -------------------------------------------------------------------------- | -------------------------------------------- |
| [`begin_record(p_type)`](../../src/include/serialization/archive.h#L46)    | 写入类型标签，返回覆盖当前定义的 `Record`    |
| [`integer(p_value)`](../../src/include/serialization/archive.h#L51)        | 写入 64 位整数                               |
| [`real(p_value)`](../../src/include/serialization/archive.h#L56)           | 写入双精度实数                               |
| [`text(p_value)`](../../src/include/serialization/archive.h#L61)           | 写入带长度的字符串                           |
| [`indices(p_values)`](../../src/include/serialization/archive.h#L66)       | 写入整数索引序列                             |
| [`tensor(p_value)`](../../src/include/serialization/archive.h#L71)         | 写入张量的形状、类型和数值                   |
| [`named(p_items)`](../../src/include/serialization/archive.h#L75)          | 逐项写入名称并调用各记录的 `serialize()`     |
| [`named(p_items, p_write)`](../../src/include/serialization/archive.h#L83) | 遍历具名记录，将名称与内容交给指定的写入函数 |
| [`named_indices(p_items)`](../../src/include/serialization/archive.h#L96)  | 按名称写入索引序列                           |

### archive::Reader

[C++ 声明](../../src/include/serialization/archive.h#L103)

-   构造　[`Reader(p_data)`](../../src/include/serialization/archive.h#L109)
-   借用　`m_data`
-   值成员　`m_depth`

| 方法与访问范围                                                             | 作用                                                             |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| [`begin_record()`](../../src/include/serialization/archive.h#L112)         | 创建当前记录的嵌套深度计数器                                     |
| [`read(p_registry)`](../../src/include/serialization/archive.h#L117)       | 按类型名调用所属基类注册的字段读取函数，类型匹配失败时返回空指针 |
| [`named_indices(p_items)`](../../src/include/serialization/archive.h#L146) | 按名称读取节点集或材料分区的索引序列                             |
| [`named(p_items)`](../../src/include/serialization/archive.h#L128)         | 按名称读取对象集合，遇到空指针即返回 `false`                     |
| [`integer()`](../../src/include/serialization/archive.h#L151)              | 读取 64 位整数                                                   |
| [`real()`](../../src/include/serialization/archive.h#L156)                 | 读取双精度实数                                                   |
| [`count()`](../../src/include/serialization/archive.h#L161)                | 读取容器长度                                                     |
| [`text()`](../../src/include/serialization/archive.h#L166)                 | 读取带长度的字符串                                               |
| [`indices()`](../../src/include/serialization/archive.h#L171)              | 读取整数索引序列                                                 |
| [`tensor()`](../../src/include/serialization/archive.h#L176)               | 读取张量的形状、类型和数值                                       |
| [`finish()`](../../src/include/serialization/archive.h#L179)               | 核对本存档成员已读取完毕                                         |
| 私有 · [`_take(p_bytes)`](../../src/include/serialization/archive.h#L189)  | 按字节数切取数据并推进读入位置                                   |

### archive::Record

[C++ 声明](../../src/include/serialization/archive.h#L17)

-   构造　[`Record(p_depth)`](../../src/include/serialization/archive.h#L22)
-   借用　`m_depth` 指向读写器的嵌套计数。构造时进入一层，离开作用域时恢复上一层。最多同时打开 64 层带类型标签的定义。

### compat::Record

[C++ 声明](../../modules/compat/record.h#L8)

-   构造　[`Record(p_pair)`](../../modules/compat/record.h#L17)
-   值成员　`m_value`、`m_type`

| 方法                                                             | 作用                           |
| ---------------------------------------------------------------- | ------------------------------ |
| [`get(p_key)`](../../modules/compat/record.h#L29)                | 按字段名读取带类型标签的旧属性 |
| [`text(p_key)`](../../modules/compat/record.h#L38)               | 提取旧记录中的字符串           |
| [`number(p_key, p_default)`](../../modules/compat/record.h#L48)  | 读取旧属性中的数值             |
| [`tensor(p_key, p_optional)`](../../modules/compat/record.h#L57) | 提取旧记录中的张量             |
| [`items(p_key)`](../../modules/compat/record.h#L73)              | 枚举旧记录中的命名属性         |
| [`indices()`](../../modules/compat/record.h#L90)                 | 将旧索引转换为整数序列         |
| [`enabled()`](../../modules/compat/record.h#L93)                 | 读取旧对象的启用标记           |

### cli::Arguments

[C++ 声明](../../applications/torchfea/arguments.h#L10)

-   值成员　`m_input`、`m_output`、`m_log`、`m_devices`、`m_convert`、`m_info`、`m_check`、`m_vtu`、`m_verbose`、`m_quiet`、`m_help`、`m_version`
