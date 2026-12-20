# TorchFEA 文档

[中文首页](../README.zh-CN.md) · [English](../README.md) · [Build](guide/build.en.md) · [Command-line solver](guide/cli.en.md)

## 安装与运行

| 任务                       | 入口                                                                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 配置环境、编译、测试或部署 | [安装 Python 包](../README.zh-CN.md#安装-python-包) · [源码构建与运行依赖](guide/build.md) · [增量编译与动态库查找](guide/interfaces.md#本地动态库与增量开发) |
| 使用已有 `.tfea` 模型      | [命令行求解器](guide/cli.md) · [指定工况与初值文件](guide/cli.md#工况选择与初始位移)                                                                          |
| 从网格开始建模             | [C3D4 受压算例](guide/workflow.md) · [Abaqus INP 导入与导出](guide/inp.md) · [从 CAD 创建悬臂梁](../README.zh-CN.md#从-cad-创建悬臂梁)                        |
| 在应用程序中调用求解器     | [Python、C++ 与 C 编程接口](guide/interfaces.md) · [C++20 头文件接口](cpp_api.md) · [C API 与句柄管理](guide/c-api.md)                                                                         |
| 使用已保存的数据           | [模型与结果回放](guide/io.md) · [旧版 NPZ 模型转换](guide/compat.md)                                                                                          |

## 有限元分析

[完整算例](guide/workflow.md)从四面体网格和材料定义开始，依次完成装配、自由度分配、预压、加压和卸载，最后求参考点转角的导数并从存档恢复平衡状态。

| 使用指南                             | 计算内容                                                | 类与方法                                                            |
| ------------------------------------ | ------------------------------------------------------- | ------------------------------------------------------------------- |
| [控制器与组件](guide/controller.md)  | 定义快照、对象持有、参数更新和重算                      | [控制器与公共协议](reference/core.md)                               |
| [CAD 建模与网格](guide/cad.md) | 实体操作、STEP、三角边界、空腔与网格集合 | [C++ and Python](guide/cad.en.md) |
| [零件、单元与曲面](guide/part.md)    | 局部编号、二次升阶、选面、积分点与三角网格              | [零件与插值](reference/part.md) · [实体单元](reference/elements.md) |
| [材料与附加能量](guide/materials.md) | 本构参数、材料分区、密度场与拓扑优化                    | [材料与能量](reference/materials.md)                                |
| [装配与约束](guide/assembly.md)      | 实例放置、参考点、边界条件、耦合、GC 与 RGC             | [装配与坐标变换](reference/assembly.md)                             |
| [载荷与工况](guide/loads.md)         | 压力、体力、集中力、力矩、弹簧、关节和接触              | [载荷族](reference/loads.md)                                        |
| [静力求解](guide/solver.md)          | 工况树、热启动、并行调度、增量回退和收敛诊断            | [求解器与结果](reference/solver.md)                                 |
| [灵敏度分析](guide/sensitivity.md)   | 载荷 Jacobian、形状与材料参数梯度、多工况目标及差分校验 | [静力灵敏度分析器](reference/solver.md#staticsensitivityanalyzer)   |

完整的[类与方法索引](reference/README.md)按名称列出类型、继承关系、成员及源码声明，包含 [INP 记录](reference/inp.md)和[存档与命令行类型](reference/archive.md)。

## 内核设计与开发

| 专题                                | 内容                                                               |
| ----------------------------------- | ------------------------------------------------------------------ |
| [内核架构](design/architecture.md)  | 装配、求解与分析的职责，设备副本与线程共享范围，稀疏组装和扩展接口 |
| [存档协议](design/archive.md)       | 模型哈希、格式版本、字段编码和多态类型注册                         |
| [伴随灵敏度](design/sensitivity.md) | 平衡方程、各工况梯度贡献和含载荷 Jacobian 的目标求导               |
| [拓扑优化模块](design/topology.md)  | 积分点材料缩放、形函数二阶导数和 FSkew 稳定化                      |
| [编码规范](design/coding-rules.md)  | 文件布局、接口命名、所有权、函数注释与格式化                       |
