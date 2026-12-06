# TorchFEA C++ 内核

`src/include/` 和 `src/kernel/` 按相同模块和基本文件名配对。仅用于 LibTorch 注册的实现直接放在 `src/kernel/` 对应模块的 `.cpp` 中。公开 C 接口位于 `include/torchfea.h`，Python 绑定位于 `python/torchfea/`。

| 旧 Python 模块 | C++ 模块入口 | 职责 |
| --- | --- | --- |
| `controller` | [controller](../src/kernel/controller.cpp) | 持有装配和求解器，调度导入、求解和归档。 |
| `inp`、`converters.inp` | [fea_inp](../src/kernel/fea_inp.cpp)、[converters/inp](../src/kernel/converters/inp.cpp) | 读取 INP 文本，将 Abaqus 标签、集合、截面和材料映射成零基索引的 Part。 |
| `model.part`、`model.assembly`、`model.reference_points` | [part](../src/include/model/part.h)、[instance](../src/include/model/instance.h)、[assembly](../src/kernel/model/assembly.cpp)、[reference_points](../src/include/model/reference_points.h) | 保存网格和实例，登记载荷、边界、参考点和约束。 |
| `Part`、`Instance` | [mesh_builder](../src/kernel/model/assembly/mesh_builder.cpp) | 将各实例的局部网格表放入同一个全局系统，按实例名解析单元块、节点集和表面。共享参考点参与同一次约化和求解。 |
| `Assembly.initialize`（约束排序） | [execution_plan](../src/kernel/model/constraints/execution_plan.cpp) | 按自由度读写关系建立约束执行顺序，检测重复写入和循环依赖。 |
| `model.elements.dimension3.tetrahedral` | [elements/factory](../src/kernel/model/elements/factory.cpp)、[dimension3/tetrahedral](../src/kernel/model/elements/dimension3/tetrahedral.cpp) | 按单元类型创建批量积分核。C3D4 根据参考四面体计算变形梯度和积分体积。 |
| `model.elements.materials.hyperelastic` | [materials/hyperelastic](../src/kernel/model/elements/materials/hyperelastic.cpp) | 计算可压缩 Neo-Hookean 应变能密度、一阶应力和解析材料切线。 |
| `model.loads.pressure` | [三角面压力](../src/kernel/model/loads/pressure_block.cpp)、[等参面压力](../src/kernel/model/loads/isoparametric_pressure.cpp) | 对线性和二次三角形、四边形面计算压力势能、节点残差和解析载荷切线。 |
| `model.loads.body_force`、`concentrate_force`、`moment` | [体力积分](../src/kernel/model/loads/body_force.cpp)、[参考点载荷](../src/kernel/model/assembly/reduced_coordinates.cpp) | 在参考构形上积分均布体力，将集中力和力矩装配到参考点的平移和旋转自由度。 |
| `model.boundarys.boundary_condition`、`model.constraints.couple` | [boundary_condition](../src/kernel/model/boundarys/boundary_condition.cpp)、[couple](../src/kernel/model/constraints/couple.cpp) | 确定固定节点和耦合节点所属的参考点，检查重叠约束。 |
| `model.assembly`、`utils.rotation` | [assembly/potential](../src/kernel/model/assembly/potential.cpp)、[assembly/reduced_coordinates](../src/kernel/model/assembly/reduced_coordinates.cpp)、[utils/rotation](../src/kernel/utils/rotation.cpp) | 复用节点切线的稀疏结构，累加单元和载荷的解析残差与切线。刚性耦合使用旋转向量的一阶和二阶解析导数，用于自由度约化。 |
| `solver.sparse_solver` | [solver/sparse_solver](../src/kernel/solver/sparse_solver.cpp) | 分解约化刚度矩阵，使用已分解的矩阵求解右端项。Linux / Windows x86-64 默认使用 oneMKL PARDISO。 |
| `solver.static.solver`、`solver.static.result` | [static/solver](../src/kernel/solver/static/solver.cpp)、[static/result](../src/kernel/solver/static/result.cpp) | Newton 迭代和能量线搜索，生成静力结果，在收敛坐标处分解刚度，静力求解器计算载荷雅可比、平衡伴随和单步或多步雅可比灵敏度。Python 的 StaticResult 持有可复用的刚度分解。 |
| `solver.dynamic.explicit`、`solver.dynamic.implicit` | [显式中心差分](../src/kernel/solver/dynamic/explicit.cpp)、[隐式 Newmark](../src/kernel/solver/dynamic/implicit.cpp) | 按旧版时间步和采样规则生成位移、速度、加速度历史。 |

可编辑 INP 与求解器共享 C++ 关键字和网格转换。编辑器按字节偏移保留原文，修改记录时由原生格式化器重建。通过 C 接口取得的文档缓冲区使用返回的长度读取，并由调用方调用 `torchfea_library_free_bytes` 释放。[INP 文档](../src/kernel/io/inp_document.cpp) · [部件转换](../src/kernel/converters/inp.cpp)

`torchfea_definition_hash` 接受 JSON 定义树、类字段描述和借用的连续小端数组缓冲区。C++ 规范化字段与集合后对 CBOR 编码计算 CRC32，同一次调用返回严格模型哈希和结果兼容哈希。新编码生成的标识与旧 Python 版不同。[模型哈希](../src/kernel/model_hash.cpp) · [C 接口](../include/torchfea.h)

[LibTorch 算子](../src/kernel/bindings/tensor_assembly.cpp) 接收 Python 传来的张量。[平衡态的 autograd 绑定](../src/kernel/bindings/equilibrium.cpp) 提取目标偏导并按 solver 给出的伴随向量对残差求导。平衡态反向节点持有正向求解时的装配快照，因此在 Python 释放模型后仍可求导。

原生 NPZ 读写位于 [io/archive](../src/kernel/io/archive.cpp)。[C99 接口](../src/torchfea.cpp) 负责句柄、异常转换和缓冲区访问。


模型类的持久化字段、继承规则和瞬态字段由 C++ 统一声明。对象记录的读写、张量精度转换和哈希使用同一套字段规则。Python 回调负责访问自定义类属性、构造对象和借用 NumPy 缓冲区。[模型记录实现](../src/kernel/io/definition_record.cpp)

模型的可编辑定义、静力结果的工况和哈希、动力结果的时间历史共用原生 NPZ 归档接口。`torchfea_archive_write_record` 在一次写入中提交求解器数据、JSON 描述和数组。每个归档含 `torchfea/record.npy`（UTF-8 JSON 字节）及按编号排列的 `torchfea/buffer_<i>.npy`（原始字节）。描述中的 `{"array":[i,dtype,shape]}` 给出元素类型和行主序形状。C 调用方通过 `torchfea_archive_read_record` 打开记录，使用 `torchfea_archive_record_view` 读取描述和数组，通过 `torchfea_archive_free_record` 释放。旧版 NumPy 对象记录的读取位于 Python 兼容层。[归档实现](../src/kernel/io/archive.cpp) · [C 接口](../include/torchfea.h)
