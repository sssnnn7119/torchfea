# TorchFEA C++ 内核

`src/include/` 和 `src/kernel/` 按功能组织。共享数据类型和简短类成员可以直接放在所属头文件，相关实现集中到同一个翻译单元。仅用于 LibTorch 注册的实现直接放在 `src/kernel/` 对应模块的 `.cpp` 中。公开 C 接口位于 `include/torchfea.h`，Python 绑定位于 `python/torchfea/`。

## 与 develop 分支的类结构对照

- `BaseElement` 持有连接表和材料，`Element3D` 负责参考几何、变形梯度、质量以及能量、残差和切线的积分。具体实体单元按 `tetrahedral`、`wedge`、`brick` 分组，各自定义形函数、Gauss 规则和面编号。`BaseSurface` 及其三角形和四边形子类提供对应的面规则和几何运算。[三维基类](../src/include/model/elements/dimension3/base.h) · [四面体规则](../src/kernel/model/elements/dimension3/tetrahedral.cpp)
- `BaseMaterial` 对单元批次选择材料参数，具体模型负责本构响应。`NeoHookeanLnJ` 继承 `NeoHookean`，Mooney–Rivlin、Yeoh、Gent 和 Arruda–Boyce 在 `InvariantHyperelastic` 中共享从不变量导数到应力和切线的计算，Ogden 在同一 `IsotropicMaterial` 接口下实现主伸长谱响应。`MaterialRegion` 用于描述分配范围和参数，构建单元时据此创建材料对象。[材料基类](../src/include/model/elements/materials/base.h) · [各向同性材料](../src/include/model/elements/materials/isotropic.h)
- `BaseObject` 提供冗余自由度计数。载荷类负责解析施加目标并计算各自的势能贡献，`BaseBoundary` 负责节点和参考点的固定掩码，`BaseConstraint` 负责从属坐标归属。`Assembly` 直接管理可编辑对象和 RGC 布局。求解时从它创建 `AssemblySnapshot`，再构建 `AssemblyAnalysis` 以组装和约化残差、切线。[装配](../src/include/model/assembly.h) · [求解快照](../src/include/model/assembly/snapshot.h) · [载荷](../src/include/model/loads/base.h) · [边界](../src/include/model/boundarys/base.h) · [约束](../src/include/model/constraints/base.h)
- `BaseSolver` 提供约化坐标布局的共同入口，静力、显式动力学和隐式动力学类各自管理求解过程，静力和动力学返回各自的结果类型。原生模型描述、归档和 LibTorch 操作由 C ABI 适配，动态历史在绑定边界按 Python 现有顺序传出。[求解器基类](../src/include/solver/basesolver.h) · [动力学结果](../src/include/solver/dynamic/result.h)

| 旧 Python 模块 | C++ 模块入口 | 职责 |
| --- | --- | --- |
| `controller` | [controller](../src/kernel/controller.cpp) | 持有装配和求解器，调度导入、求解和归档。 |
| `io.FEA_INP` | [FeaInp](../src/include/io/inp.h)、[INP 模型导入](../src/kernel/io/inp.cpp) | 读写 Abaqus 文档，将标签、集合、截面和材料映射成零基索引的 Part。 |
| `io.Archive` | [Archive](../src/include/io/archive.h) | 编解码 NumPy 条目，读写 NPZ 文件及结构化记录。 |
| `model.part`、`model.assembly`、`model.reference_points` | [part](../src/include/model/part.h)、[instance](../src/include/model/instance.h)、[assembly](../src/kernel/model/assembly.cpp)、[reference_points](../src/include/model/reference_points.h) | 保存网格和实例，登记载荷、边界、参考点和约束。 |
| `Part`、`Instance` | [mesh_builder](../src/kernel/model/assembly/mesh_builder.cpp) | 将各实例的局部网格表放入同一个全局系统，按实例名解析单元块、节点集和表面。共享参考点参与同一次约化和求解。 |
| `Assembly.initialize`（约束排序） | [装配](../src/kernel/model/assembly.cpp) | 按自由度读写关系检查约束的重复写入和循环依赖。 |
| `model.elements.dimension3.tetrahedral` | [实体单元构造](../src/kernel/model/elements/base.cpp)、[dimension3/tetrahedral](../src/kernel/model/elements/dimension3/tetrahedral.cpp) | 按类型创建三维单元。C3D4 提供线性四面体规则，三维基类负责批量积分。 |
| `model.elements.materials.hyperelastic` | [materials/hyperelastic](../src/kernel/model/elements/materials/hyperelastic.cpp) | 计算可压缩 Neo-Hookean 应变能密度、一阶应力和解析材料切线。 |
| `model.loads.pressure` | [压力载荷](../src/kernel/model/loads/pressure.cpp) | 对线性和二次三角形、四边形面计算压力势能、节点残差和解析载荷切线。 |
| `model.loads.body_force`、`concentrate_force`、`moment` | [体力积分](../src/kernel/model/loads/body_force.cpp)、[参考点载荷](../src/kernel/model/loads/reference_point_load.cpp) | 在参考构形上积分均布体力，将集中力和力矩装配到参考点的平移和旋转自由度。 |
| `model.loads.penalty_dof`、`spring` | [自由度罚载荷](../src/kernel/model/loads/penalty_dof.cpp)、[弹簧](../src/kernel/model/loads/spring.cpp) | 在 RGC 布局中装配节点或参考点的罚约束，以及参考点之间或参考点到固定点的轴向弹簧。 |
| `model.boundarys.boundary_condition`、`model.constraints.couple` | [boundary_condition](../src/kernel/model/boundarys/boundary_condition.cpp)、[刚性耦合](../src/kernel/model/constraints/coordinate_fields.cpp) | 确定固定节点和耦合节点所属的参考点，检查重叠约束。 |
| `model.assembly`、`utils.rotation` | [装配分析](../src/kernel/model/assembly/analysis.cpp)、[坐标约化](../src/kernel/model/assembly/reduced_coordinates.cpp)、[旋转](../src/kernel/utils/rotation.cpp) | 复用实体单元的压缩稀疏结构，按全局 RGC 索引累加各载荷的残差和 COO 切线。刚性耦合使用旋转向量的一阶和二阶解析导数。 |
| `solver.sparse_solver` | [solver/sparse_solver](../src/kernel/solver/sparse_solver.cpp) | 分解约化刚度矩阵，使用已分解的矩阵求解右端项。Linux / Windows x86-64 默认使用 oneMKL PARDISO。 |
| `solver.static.solver`、`solver.static.result` | [static/solver](../src/kernel/solver/static/solver.cpp)、[静力结果](../src/include/solver/static/result.h) | Newton 迭代和能量线搜索，生成静力结果，在收敛坐标处分解刚度，静力求解器计算载荷雅可比、平衡伴随和单步或多步雅可比灵敏度。Python 的 StaticResult 持有可复用的刚度分解。 |
| `solver.dynamic.explicit`、`solver.dynamic.implicit` | [显式中心差分](../src/kernel/solver/dynamic/explicit.cpp)、[隐式 Newmark](../src/kernel/solver/dynamic/implicit.cpp) | 按旧版时间步和采样规则生成位移、速度、加速度历史。 |

Python 装配入口直接调用 C++ 的 `Assembly::initialize()`。装配先为实例、参考点及其他对象分配 RGC 和偏移量，再准备部件的参考几何、绑定实例、初始化载荷及条件。约束依赖检查完成后，装配生成保留 DOF 索引，供 GC 和 RGC 双向转换。工况启用状态变化时重建索引，并将已有 RGC 投影到新的 GC 布局。[原生装配初始化](../src/kernel/model/assembly.cpp) · [原生坐标布局](../src/kernel/model/assembly/reduced_coordinates.cpp)

三维单元持有连接表、参考节点、积分几何和材料。登记载荷时直接调用具体构造函数，装配快照按值保存载荷对象。每次分析复制这些对象，再调用 `initialize(assembly)` 准备积分数据或 RGC 索引。载荷从总体 RGC 提取自身所需的位移和转角，计算势能以及带索引的残差和切线。显式动力学沿用同一接口，只请求残差。装配汇总贡献，再按约束约化残差和切线。[载荷接口](../src/include/model/loads/base.h) · [单元初始化](../src/kernel/model/elements/dimension3/base.cpp) · [装配](../src/kernel/model/assembly/analysis.cpp)

可编辑 INP 与求解器共享 C++ 关键字和网格转换。`FEA_INP` 持有可编辑的记录，`to_controller()` 将文档转换为模型，`from_part()` 创建包含部件网格和集合的文档。编辑器按字节偏移保留原文，修改记录时由原生格式化器重建。通过 C 接口取得的文档缓冲区使用返回的长度读取，并由调用方调用 `torchfea_library_free_bytes` 释放。[Python 文档](../python/torchfea/io/inp.py) · [INP 文档内核](../src/kernel/io/inp_document.cpp)

`torchfea_definition_hash` 接受 JSON 定义树、类字段描述和借用的连续小端数组缓冲区。C++ 规范化字段与集合后对 CBOR 编码计算 CRC32，同一次调用返回严格模型哈希和结果兼容哈希。新编码生成的标识与旧 Python 版不同。[模型哈希](../src/kernel/model_hash.cpp) · [C 接口](../include/torchfea.h)

[LibTorch 算子](../src/kernel/bindings/tensor_assembly.cpp) 接收 Python 传来的张量。[平衡态的 autograd 绑定](../src/kernel/bindings/equilibrium.cpp) 提取目标偏导并按 solver 给出的伴随向量对残差求导。平衡态反向节点持有正向求解时的装配快照，因此在 Python 释放模型后仍可求导。

控制器定义模型归档字段，结果类定义结果归档字段，各自负责恢复对应对象。`Archive` 负责 NumPy 条目、NPZ 容器和结构化记录的读写。C99 接口负责句柄、异常转换和缓冲区访问。[控制器](../src/kernel/controller.cpp) · [静力结果](../src/include/solver/static/result.h) · [原生归档](../src/kernel/io/archive.cpp)


模型类的持久化字段、继承规则和瞬态字段由 C++ 统一声明。对象记录的读写、张量精度转换和哈希使用同一套字段规则。Python 回调负责访问自定义类属性、构造对象和借用 NumPy 缓冲区。[模型记录实现](../src/kernel/io/definition_record.cpp)

模型的可编辑定义、静力结果的工况和哈希、动力结果的时间历史共用原生 NPZ 归档接口。`torchfea_archive_write_record` 在一次写入中提交求解器数据、JSON 描述和数组。每个归档含 `torchfea/record.npy`（UTF-8 JSON 字节）及按编号排列的 `torchfea/buffer_<i>.npy`（原始字节）。描述中的 `{"array":[i,dtype,shape]}` 给出元素类型和行主序形状。C 调用方通过 `torchfea_archive_read_record` 打开记录，使用 `torchfea_archive_record_view` 读取描述和数组，通过 `torchfea_archive_free_record` 释放。旧版 NumPy 对象记录的读取位于 Python 兼容层。[归档实现](../src/kernel/io/archive.cpp) · [C 接口](../include/torchfea.h)
