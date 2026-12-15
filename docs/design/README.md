# 设计资料与既有专题

[返回使用说明书](../README.md) · [English overview](../../README.md) · [中文项目首页](../../README.zh-CN.md)

这里保留了架构演进、编码约定和原有接口专题。查阅当前模型的运行流程、对象关系和各类方法，请从[说明书](../README.md)或[类与方法索引](../reference/README.md)进入。

## 运行与建模

| 需求                                          | 文档                                                                       |
| --------------------------------------------- | -------------------------------------------------------------------------- |
| 已有 `.tfea`，运行计算、查看结果、批处理      | [命令行求解器](cli/README.zh-CN.md) · [Command-line solver](cli/README.md) |
| 用 Python 建模或计算梯度                      | [Python 接口与灵敏度](PYTHON.md)                                           |
| 读取和导出 Abaqus 输入文件                    | [INP 转换及限制](INP.md)                                                   |
| 将旧 Python 或 C++ 模型从 `.npz` 转为 `.tfea` | [旧模型转换模块](../../modules/compat/README.md)                           |
| 从 C 或 C++ 程序调用共享库                    | [C API 与 SDK](CAPI.md)                                                    |

## 构建与依赖

-   [完整源码构建与常见问题](../../README.zh-CN.md#从源码构建)
-   [命令行求解器构建、运行依赖和测试](cli/BUILD.md)

## 内核开发

-   [本体与 Runtime 合并、设备迁移和线程浅拷贝](ARCHITECTURE.md#本体与-runtime-合并)
-   [组件树、自由度与求解流程](ARCHITECTURE.md#1-整体关系)
-   [C++ 编码规范](CODING_RULES.md)
-   [拓扑建模模组](TOPOLOGY.md) 支持在 C++、C 和 Python 中添加逐高斯点材料权重和空单元惩罚。
