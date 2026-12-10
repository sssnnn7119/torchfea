# TorchFEA C++ 静力内核迁移要求

以 `develop` 的 Python 提交 `243499660ec8548c0cbec2ae74115e40b2d2f6b1` 为固定基准。类的直接父类、对象引用关系、方法行为和数值算法均以该提交的源码为准。源文件可用 `git show 2434996:src/torchfea/<路径>` 查阅。

本阶段覆盖原生模型的静力路径，从部件、实例和工况定义，到装配、求解、结果与静力灵敏度。UI、CAD 和动力学推迟到后续阶段。共用类按方法划分范围，例如保留 `Assembly.initialize` 和静力装配，推迟 `Assembly.initialize_dynamic`。静力模型仍须能直接从已有节点、单元和集合构造。

## 第一版直接移植规则

逐类、逐函数翻译。保留 Python 的类名、函数名、方法名、形参和局部变量的原始拼写，包括大小写、缩写和下划线。保留函数所属的类或模块、形参顺序和默认值、返回内容、直接父类、覆写关系、对象共享关系、调用者与被调用者，以及调用顺序、分支、循环和算法。已有辅助方法保留其归属。头文件内可以按职责排列声明，函数体仍按源码执行顺序翻译。

已确认的 C++ 类型命名例外如下。构造函数、实现、类型注册、C API 业务函数和调用方同步使用新类型名；存档类型标识继续使用 Python 原名，以保持已有 NPZ 模型兼容。下方继承关系表仍以 Python 原名标识这些类型。

| 原名 | C++ 类型名 |
| --- | --- |
| `Boundary_Condition` | `BoundaryCondition` |
| `Boundary_Condition_RP` | `BoundaryConditionRp` |
| `FEA_INP` | `FeaInp` |
| `Materials_Base` | `MaterialsBase` |
| `Element_3D` | `Element3D` |
| `Concentrate_Force` | `ConcentrateForce` |
| `Penalty_DoF` | `PenaltyDof` |
| `Spring_RP_RP` | `SpringRpRp` |
| `Spring_RP_Point` | `SpringRpPoint` |

`FEAController`、`SingleDoFJoint`、`SparseLU` 明确保留现有拼写。

已确认的属性访问命名调整：原生 C++ 的同名 getter/setter 重载统一改成 `get_xxx()` / `set_xxx(...)`，覆盖密度、NeoHookean 材料参数、实例外表面、载荷、延续因子、接触、罚函数、弹簧和关节参数。相关只读模型属性也使用 `get_` 前缀，包括部件单元名称、实例节点/单元/曲面/节点集合、装配引用和实际线性后端。`Instance` 原有的 `set_nodes()` 是节点集合查询，改名为 `get_node_sets()`。此次调整保持返回类型、Tensor 共享或副本语义、存档字段名和数值算法不变；C API、C++ 包装与 Python 的现有公开名称保持不变。

已确认的 C++ 基础冗余清理例外：`FEAController` 的 `model_hash` 属性适配只保留等价的 `get_model_hash()` 入口，设备转移实现合入 `change_device()`。`BaseBoundary`、`BaseConstraint`、`BaseLoad` 和 `Instance` 中仅调用父类的覆写，以及 `BaseBoundary` 与父类实现相同的默认覆写，直接继承父类方法。`Instance::extract_surfaces`、`StaticImplicitSolver::get_total_energy` 和 `get_stiffness_matrix` 直接返回被调用函数的结果，省去临时变量或原样解包再组装。上述清理保持数值算法、直接继承关系、虚函数行为、对象共享关系和序列化字段不变。

`Assembly` 的初始化辅助步骤直接作为本类的私有非静态成员函数，通过 `this->` 访问成员，不再保留 Python 的 `_Initializer` 嵌套类型。`initialize()` 按原顺序调用实例与部件关联、坐标布局建立、对象初始化、启用对象收集和自由度定义。命名注册表已由 `std::map` 按键排序，移除空的 `_sort_objects` 步骤。

已确认的坐标状态归属调整：`Assembly` 只持有坐标块形状、自由度掩码和索引，`m_GC`、`m_RGC` 由 `BaseSolver` 持有。求解器绑定已初始化的装配时创建初始坐标，沿用零初值及参考点末分量 `1e-5`；省略求解初值时，按当前自由度掩码从自身保留的 `RGC` 提取 `GC`。求解后由求解器保存最后接受的 `GC` 和重建、细化后的 `RGC`，设备迁移与计算图清理一并遍历这些状态。坐标状态不加入模型序列化字段，结果继续独立保存坐标快照。

Tensor 遍历协议统一声明在 `interfaces.h` 的 `TensorTraversable` 接口中，以纯虚函数 `detach_tensor_attributes()` 列举成员。`Serializable` 提供默认空实现；`BaseSurface` 实现该接口，`BaseResult` 由具体结果类实现该接口。`TensorGraph` 通过接口调用并共享访问记录，不再按同名方法探测类型。该接口属于 C++ 遍历设施，不加入 Python 存档类型标识和继承链。

已确认的模型身份规则调整：只保留 `model_hash` 一套哈希，删除结果兼容哈希的接口、结果成员和存档字段。哈希表示模型定义，保留几何、网格拓扑、材料、集合及对象类型和关联；`BaseLoad::_parameters`、由 `WorkCondition` 管理的对象启停标志、整个求解器（含算法设置、`GC`、`RGC` 和缓存）均不参与。正负零按相同数值处理。模型与结果使用同一个模型身份，读取结果后先通过 `set_work_conditions()` 恢复工况，再按该工况重建自由度布局。该规则替代 Python 基准的哈希语义，不保留旧哈希的兼容实现。

成员和形参按项目约定分别加 `m_`、`p_`，访问当前对象的非静态成员显式写 `this->`。例如，类型 `Element_3D` 按上表改为 `Element3D`，方法 `potential_Energy` 和局部量 `R` 保留原拼写，形参 `GC_now` 写为 `p_GC_now`，`self.assembly` 写为 `this->m_assembly`。对原有私有字段以前缀替换前导私有标记，如 `self._RGC` 写为 `this->m_RGC`。序列化键和基于名称的查找仍使用基准中的原名。

Python 同一局部变量在不同阶段保存不同类型时，C++ 按阶段拆成静态类型的局部变量，保留原有操作顺序。例如列表拼接成张量时，收集用的容器加 `_list` 后缀，拼接后的张量沿用原变量名。

C++ 仅在 Python 基准已有日志调用的位置记录日志，并沿用相同的级别和字段。Python 的 `print` 保留为终端输出。

Python 特殊方法映射为对应的 C++ 语法，例如 `__init__` 映射为构造函数。遇到 C++ 关键字、保留标识符或加前缀后的重名，只作必要的拼写适配，并在对应声明旁标明 Python 原名。具体张量运算和线性求解调用采用已约定的 LibTorch 与 Eigen 后端。

已确认的基准缺陷修复：`SpringRpRp` 省略原长时，首次装配初始化即按两个参考点的初始距离设置原长。自由度索引由 `initialize` 建立，之后修改 `rest_length` 即可直接计算新的力、切线和势能。

接触载荷自身的 Jacobian 可参与静力灵敏度目标。逐列求导使用临时载荷参数，并保留设计变量经原参数传入的计算图。多工况计算中，更新载荷参数的设计回调在各自的工况上执行。回归验收以重新求解平衡、重新计算 Jacobian 后的目标函数中心差分为准。

## 类与对象关系

下表使用 **Python 原名** 标识类型，每行仅列直接子类。C++ 类型沿用表中的原名，拼写适配遵循上节规则。

| 父类 | 本阶段的直接子类 |
| --- | --- |
| `Serializable` | `FEAController`、`Assembly`、`WorkCondition`、`Part`、`_Surfaces`、`BaseObj`、`BaseElement`、`Materials_Base`、`BaseSolver` |
| `BaseObj` | `Instance`、`ReferencePoint`、`BaseBoundary`、`BaseConstraint`、`BaseLoad` |
| `BaseBoundary` | `Boundary_Condition`、`Boundary_Condition_RP` |
| `BaseConstraint` | `Couple` |
| `BaseLoad` | `ContinuousLoad`、`ContactBase`、`_PenaltyJoint`、`Spring_RP_RP`、`Spring_RP_Point` |
| `ContinuousLoad` | `BodyForce`、`Concentrate_Force`、`Moment`、`Penalty_DoF`、`Pressure` |
| `ContactBase` | `ContactSelf`、`Contact` |
| `_PenaltyJoint` | `SingleDoFJoint`、`SphericalJoint` |
| `BaseElement` | `Element_3D` |
| `Element_3D` | `C3D4`、`C3D10`、`C3D6`、`C3D15`、`C3D8`、`C3D20` |
| `BaseSurface` | `T3`、`T6`、`Q4`、`Q8` |
| `Materials_Base` | `LinearElastic`、`NeoHookean`、`_InvariantHyperelastic` |
| `NeoHookean` | `NeoHookeanLnJ` |
| `_InvariantHyperelastic` | `MooneyRivlin`、`Yeoh`、`Gent`、`ArrudaBoyce`、`Ogden` |
| `BaseSolver` | `StaticImplicitSolver` |
| `BaseResult` | `StaticResult` |

`BaseSurface`、`BaseResult` 和 `SparseSolver` 保持独立的业务类型层次，前两者通过 `TensorTraversable` 接口参与 Tensor 遍历。`ContinuationLoad` 是 `ContinuousLoad` 的公开别名。序列化标识、子类注册和单元工厂依赖 Python 类型关系，迁移时一并对照。

- `FEAController` 持有装配和求解器。初始化顺序为先初始化装配，再将同一装配交给求解器。
- `Assembly` 按名称管理部件、实例、参考点、载荷、边界和约束。`Instance` 通过 `part_name` 关联装配中的 `Part`。同一部件可供多个实例共享，各实例保有自己的变换和自由度映射。
- `BaseSolver` 持有当前分析的 `GC`、`RGC`。装配负责坐标布局、映射和装配计算；多个求解器绑定同一装配时，各自维护坐标状态。
- `Part` 持有节点、单元块与集合。材料分配在单元块上，保留对整个块或指定单元子集的赋值语义。`WorkCondition` 保留载荷数据和对象启停状态。
- 静力 INP 读写继续区分格式对象和原生模型对象，由转换层负责映射。同名的 `inp.Instance` 与 `model.Instance` 各有自己的类型身份。

### 模型类型的注册与存档

内置类在头文件中声明 `static constexpr m_archive_name`，由直接父类的存档名和本类在 Python 中的短名编译期拼接。读档使用 C++ 内置类型表。模型 NPZ 保存模型数据和模型哈希。编译时检查内置存档名的唯一性。

原生扩展在程序初始化时调用一次 `Serializable::register_subclass<T, Base>(name, factory)`，传入具体类型、已注册的直接父类、类名与恢复函数。存档类型标识由父类标识和类名拼接而成。读档进程需要链接相应子类的实现并完成注册。也可以在已链接的子类实现文件中用这次调用初始化一个命名空间级常量，让模块初始化时完成登记。对于多层自定义继承，先登记父类。Python 端定义同名、同继承链和同字段的类后，可以双向读写同一份 NPZ。

子类覆盖 `attribute_values() const`，先调用父类实现，再按存档字段名添加自己的数据。普通字段用 `_serialize_obj(value)`，嵌套模型对象用 `child->_serialize()`。恢复函数接收已解码的字段，用它们构造并还原具体对象，包括父类的持久状态。[自定义压力载荷与双向读写测试](../tests/cpp/test_persistence.cpp)

## 算法与接口

| 基准源码（相对 `src/torchfea/`） | 必须保持的行为 |
| --- | --- |
| `model/elements/` | 单元节点和面的局部编号、形函数与导数、积分点及权重、变形梯度、材料能量与本构切线、应力与切线的指标顺序。 |
| `model/loads/`、`model/constraints/`、`model/boundarys/` | 各类型的作用对象、局部坐标和符号约定、载荷因子、力和切线贡献、接触候选筛选与更新、边界和耦合对自由度的处理。 |
| `model/assembly.py` | 对象初始化和启停顺序、冗余坐标与约化坐标的映射、约束的正向重建和反向归并、残差及稀疏切线装配。 |
| `solver/static/solver.py`、`solver/sparse_solver.py` | Newton 迭代、线搜索、载荷增量接受与切回、线性求解后端选择与回退、收敛及失败条件，以及现有 Jacobian、单步和多步灵敏度路径。 |
| `controller.py`、`solver/static/result.py`、`model_hash.py` | 初始化与复用行为、静力结果字段、模型持久化标识与结果兼容性判断。 |

LibTorch 是主要计算库，负责单元、材料、装配和自动微分等张量计算；Eigen 是稀疏线性方程组的求解接口，提供内置直接求解器 `Eigen::SparseLU`。x86 目标还支持通过 MKL 运行库调用原生 PARDISO。Tensor 与 Eigen 稀疏矩阵的转换集中在求解器边界。直接法在 CPU 上求解，合并 COO 重复项，支持向量和多列右端项，并复用同一矩阵的分解。浮点 Tensor 右端项的解返回到原 device 和 dtype。

迁移须保留基准中的形状、dtype、device、广播、可微路径和原地更新语义。第一版直接通过 C++ 接口调用内核，保留基准中建立、使用和释放计算图的位置，以及灵敏度回调和伴随方程的执行顺序。

## 多平台编译与后端选择

LibTorch 由外部提供，按目标平台和设备选择 SDK。其余原生开源依赖的源码直接放入仓库的 `thirdparty/`，各平台从同一份源码构建。更新依赖时同步更新上游版本、源码包校验值和许可证。当前内核使用其中的 Eigen、cKDTree、libzip 和 zlib。[依赖来源与版本](../thirdparty/README.md)

同一份源码须能在 Linux、Windows 和 macOS 上编译、链接 C++ 内核并运行原生调用程序。按**目标处理器架构**编译直接求解后端。所有目标均支持 `Eigen::SparseLU`。x86 目标用 GCC、Clang 或 MSVC 构建时均启用 PARDISO 运行时加载。

| 稀疏求解模式 | 行为 |
| --- | --- |
| 自动直接法，x86 | 对 `float64` 矩阵优先使用可用的 PARDISO。其他 dtype、运行库不可用、初始化或分解失败、求解报错，或求解结果含 NaN / Inf 时，使用 `Eigen::SparseLU` 求解同一矩阵。已分配的 PARDISO 资源须释放，该矩阵后续右端项复用 `Eigen::SparseLU` 分解。 |
| 自动直接法，其他架构 | 直接使用 `Eigen::SparseLU`，包括 macOS arm64。 |
| 显式选择直接后端 | 指定 PARDISO 时，平台、运行库或 dtype 不满足条件，或求解过程失败，均向调用方报告错误。为兼容 Python 接口，显式指定 `backend="scipy"` 时直接调用 `Eigen::SparseLU`。 |
| CG 迭代法 | 使用 LibTorch 在原设备上对 CSR 矩阵执行 CG，沿用 Python 的初始猜测和相对残差平方停止准则。 |

`Eigen::SparseLU` 自身不做矩阵均衡，尺度差异大的系统可能与 Python 的 SciPy SuperLU 产生不同的数值误差。静力求解器先按基准实施对角缩放。在 CPU 上、连续超过五次步长系数小于 `0.1`，或缩放残差的最大绝对值小于 `0.01` 时选直接法，其余情况走 CG。切换判断、CG 容差与迭代上限以 `StaticImplicitSolver._solve_linear_equation` 为准。

## 对照验收

同一组输入分别运行固定提交的 Python 实现和直接调用内核的 C++ 实现。先逐模块核对名称、成员归属、直接继承、覆写和函数调用关系，再按单元、装配、整模求解三个层次对照数值。类关系、索引、集合、张量形状、启停和收敛状态逐项相等。浮点量沿用对应测试的精度要求，并核对能量、残差、切线、解和灵敏度。对载荷切回和失败用例，还要核对最后接受的载荷因子和返回状态。

静力对照优先复用基准提交的 `tests/model/`、`tests/examples/test_joint_chain_gravity.py`、`tests/test_inp_roundtrip.py`、`tests/test_abaqus_export.py` 和 `tests/test_model_hash.py`。单元、材料与梯度可从 `examples/element_test/`、`examples/material_test/`、`examples/gradient_test/` 补充输入。

构建验收覆盖 Linux x86_64、Windows AMD64 和 macOS arm64。在每个平台用原生 C++ 入口对同一稀疏系统验证解与残差。在 x86 上分别验证 PARDISO 正常求解、运行库不可用时自动回退到 `Eigen::SparseLU`、显式指定 PARDISO 时报告失败。在 arm64 上验证 `Eigen::SparseLU` 的直接求解路径。行为对照见基准提交的 `tests/model/test_sparse_direct_solver.py` 和 `tests/model/test_sparse_cg.py`。

## 后续阶段：C API 与跨语言计算图

完成第一版内核后，再封装 C API 和语言绑定，并在各目标平台从调用端加载动态库。C API 业务函数导出名使用 `torchfea_function_类名_方法名`，类名与实际内核类逐字一致。不透明句柄使用 `torchfea_handle_` 前缀，创建函数使用 `torchfea_create_` 前缀，销毁函数使用 `torchfea_destroy_` 前缀，后接类名的 `snake_case` 拼写。选项类型及其默认值函数统一使用 `torchfea_options_` 前缀。以下为该阶段的接口和验收要求。

调用方可以在进入内核前用设计变量 `x` 构造非叶张量，如材料参数 `d = 1 + x²`。通过 C API 设置 `d` 后，必须能求得目标对调用方原始 `x` 的总导数。调用方也可以取出位移或载荷 Jacobian，组合出自己的标量目标，再交回内核做灵敏度计算。

- **共享 LibTorch 运行时的绑定**通过不透明 C 句柄双向传递活的 Tensor。语言适配层须保留张量的 autograd 历史，内核保留引用直到相应反向计算完成。把数据地址重新包装成张量再设置 `requires_grad` 会产生新的求导起点。DLPack 可用于共享存储，其数据描述本身不携带上游求导关系。[DLPack C API](https://dmlc.github.io/dlpack/latest/c_api.html)
- **使用独立自动微分引擎的绑定**须通过 C API 显式衔接导数。调用方维护自己的上游图，内核返回边界变量的伴随量，调用方用向量–雅可比积（VJP）继续向上游传播。需要 JVP 或高阶导数的 Jacobian 灵敏度路径，绑定须提供相应的导数操作，并对不支持的操作明确报错。
- **保留原版回调和伴随算法的语义。** 调用方能完成 `apply_func` 的参数映射，并用 `compute_objective_func` 或多工况版本读取本次求导使用的结果张量。内核用 Eigen 求解伴随方程，按基准合并目标对设计变量的显式导数和经平衡残差传播的贡献。原版为位移、设计变量建立局部求导叶子的步骤可保留，但返回的设计梯度必须能作为上游图的 VJP 种子。图的清理只释放本次计算持有的引用。

**验收用例。** 在调用端构造 `d = 1 + x²`，经 C API 传给基准测试中的单自由度系统 `d·u + u³ = p`，再在调用端构造目标 `L = u² + d`。固定载荷，在非零 `x` 处核对原始变量的梯度 `dL/dx = 2x · (1 − 2u²/(d + 3u²))`，并用中心差分复核。这同时检验传入的非叶参数、传出的位移和目标的显式设计项。单步和多步载荷 Jacobian 目标另与基准 `tests/model/test_static_sensitivity.py` 对照。
