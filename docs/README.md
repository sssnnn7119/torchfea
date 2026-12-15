# TorchFEA 使用说明书

[中文项目首页](../README.zh-CN.md) · [English](../README.md) · [类与方法索引](reference/README.md) · [设计资料](design/README.md)

TorchFEA 求解三维实体的静力平衡，计算位移、应力、载荷响应和设计灵敏度。C++ 内核负责有限元计算。C 接口和 Python 包提供编程入口，命令行程序读取模型文件并输出各工况的结果。

[C3D4 单元受压算例](guide/workflow.md)包含预压、加压、卸载、平衡状态恢复和灵敏度分析。模型的 18 个广义位移分量经边界条件和刚性耦合约束后，仅保留参考点绕 Y 轴的转角作为独立自由度。算例给出平衡转角及其对压力和初始节点坐标的导数。

[软体执行器两步加压算例](guide/sensitivity.md#两工况转角增量对节点坐标和材料参数的导数)将初始节点坐标和两个材料参数拼接为设计向量，以两个工况下参考点绕 Y 轴的平衡转角之差为目标，计算形状和材料参数灵敏度。

## 整体流程

| 阶段   | 输入和操作                                                                                    | 产物                                               |
| ------ | --------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 建模   | 创建 `PartDefinition` 或从 INP 提取零件。在 `AssemblyDefinition` 中登记实例、约束、边界和载荷 | 可复用的模型定义                                   |
| 初始化 | `FEAController.initialize()` 建立组件关系并分配自由度                                         | CPU 装配、完整坐标 RGC 与独立坐标 GC 的对应关系    |
| 工况   | `solver.add_step()` 按名称登记绝对载荷目标和父工况                                            | 指定加载顺序的工况树                               |
| 求解   | `controller.solve()` 准备设备装配，工作线程按依赖关系领取工况                                 | 各工况的求解状态及收敛工况的独立广义位移和载荷参数 |
| 后处理 | `gc_to_rgc()` 恢复完整位移。`prepare()` 和 `apply()` 恢复计算所需的几何与工况                 | 节点位移、参考点转角、积分点物理量和力             |
| 灵敏度 | 将模型定义与收敛结果交给 `StaticSensitivityAnalyzer`，在定义副本上绑定设计变量并重建 CPU 装配 | 载荷 Jacobian 和设计梯度                           |
| 存档   | `save_model()` 保存装配定义和求解器工况树，`result.save()` 保存单步结果                       | `.tfea` 与 `.tres` 文件                            |

## 模块说明

| 章节                                    | 内容                                                             | 类与方法                                                                           |
| --------------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [控制器与公共组件](guide/controller.md) | 定义、参数、本体、继承关系、对象持有和生命周期                   | [控制器与基类](reference/core.md)                                                  |
| [零件、单元与曲面](guide/part.md)       | 局部编号、二次升阶、选面、形函数、积分和场量                     | [零件与插值](reference/part.md) · [三维单元](reference/elements.md)                |
| [材料与附加能量](guide/materials.md)    | 八种材料、区域指派、加权材料、体积分数和 FSkew 惩罚              | [材料与拓扑优化](reference/materials.md)                                           |
| [装配与约束](guide/assembly.md)         | 实例放置、参考点、边界、耦合、GC 与 RGC、整体组装                | [装配与坐标变换](reference/assembly.md)                                            |
| [工况与载荷](guide/loads.md)            | 参数排列、工况插值、压力、体力、力矩、弹簧、关节与接触           | [载荷族](reference/loads.md)                                                       |
| [静力求解](guide/solver.md)             | 热启动、设备调度、载荷增量、迭代收敛、线性后端和日志             | [求解器与结果](reference/solver.md)                                                |
| [灵敏度分析](guide/sensitivity.md)      | 独立分析与离线求导、压力响应、设计导数、多工况目标与中心差分验证 | [分析器](reference/solver.md#staticsensitivityanalyzer)                            |
| [模型与结果文件](guide/io.md)           | 存档与回放、INP 转换、旧版 NPZ 模型导入                          | [INP 记录](reference/inp.md) · [存档与转换](reference/archive.md)                  |
| [编程接口与命令行](guide/interfaces.md) | 同一悬臂梁的 C++、C、Python 与 CLI 入口，句柄管理和动态库加载    | [C 头文件](../include/torchfea.h) · [Python 类型](../python/torchfea/__init__.pyi) |

## 常用入口

-   [安装 Python 包](../README.zh-CN.md#安装-python-包) · [从源码构建](../README.zh-CN.md#从源码构建) · [源码算例](../README.zh-CN.md#示例)
-   [运行已有模型](design/cli/README.zh-CN.md) · [CLI 构建与依赖](design/cli/BUILD.md) · [旧模型转换](../modules/compat/README.md)
-   [原有设计与接口专题](design/README.md) · [架构记录](design/ARCHITECTURE.md) · [编码规范](design/CODING_RULES.md)
