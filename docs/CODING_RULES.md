# TorchFEA C++ 编码规范

本规范适用于 TorchFEA 的 LibTorch 内核、对外 C 接口及其 C++ 适配代码。命名和文件布局沿用 cpgeo 的习惯。下文的路径和签名用于示范新代码的写法。

## 本次架构重构

本次重构仅调整架构本身，包括职责划分、接口、数据组织、对象所有权和生命周期。算法沿用重构前的旧实现，保持原有计算公式、求解策略和数值语义，并通过旧实现算例与数值对照验证等价性。算法优化或替换作为独立任务讨论和实施。具体范围见[新内核架构](ARCHITECTURE.md#重构范围)。

本体的以下成员在 private 区按定义、参数、运行时的顺序声明。只读定义共享指针命名为 `m_definiition`，工作参数值命名为 `m_parameters`，按设备持有具体运行时共享指针的表命名为 `m_runtimes`。三维实体单元的 `m_runtimes` 统一在 `Element3D` 中声明，派生类只声明定义和参数。子定义沿用 `_def` 后缀，如 `m_elements_def`。运行态引用子快照时沿用 `_runtime` 后缀，如 `m_elements_runtime`。本体的子组件按领域名称命名，如 `m_elements` 和 `m_materials`。

组件定义中，按名称引用实例、节点集、曲面、参考点时，分别使用 `m_instance_name`、`m_node_set_name`、`m_surface_name`、`m_rp_name`。多个同类目标在名称末尾编号，例如 `m_rp_name1` 和 `m_rp_name2`。已解析的对象直接用自己的 `get_rgc_slice()` 查询区间。Runtime 缓存的力和切线装配索引分别命名为 `m_force_indices` 和 `m_tangent_indices`。返回结果中的索引由所属记录区分，保留 `ForceContribution::m_indices` 和 `ForceAndTangent::m_indices`。

父定义通过 `std::shared_ptr<const 子定义类型>` 持有子定义。实例用 Part 注册名表达跨分支引用。拓扑和集合使用 STL，初始数值放在具体的 Parameters 值成员中。载荷定义保存作用目标，载荷数值归工况管理。

存储类型和布局的调整保留原有数据语义、选择标识、编号约定、节点顺序及积分规则。曲面用单元块名称、块内零起始行号和 Abaqus 局部面号定义，面号在内核中沿用零起始约定，面节点连接关系由运行时按单元类型提取。

每个具体组件在同一个头文件中声明四个具名类型。例如 C3D4 对应 `C3D4Definition`、`C3D4Parameters`、`C3D4Runtime` 和 `C3D4`。没有连续输入时，仍声明继承 `EmptyParameters` 的具体参数结构体。参数的复制和分离均返回该具体类型。可复用的计算放在公共 Runtime 基类，构建时创建具体 Runtime，并将同一个快照登记到本体和父节点。

`m_parameters` 保留为具体 Parameters 结构体，结构体的数据成员全部使用 `torch::Tensor`。具体本体按值持有参数。不同物理量保留具名字段，并逐个说明形状、单位、默认值和广播规则。可选 Tensor 字段保留原有未定义值语义。拓扑、名称和离散选择归入 Definition。

本体初始化时，使用定义中参数的 `detached()` 逐字段复制到独立的 CPU 张量并分离计算图。后续调用 `set_parameters()` 以及 `get_parameters()` 时，使用保留计算图的 `clone()`。具体本体只覆写一个公开的 `set_parameters(const ComponentParameters &)`。写入前检查记录的实际类型，再检查该组件的输入约束。类型不匹配时抛出异常，保留已有参数。Runtime 创建时读取本体当前工作参数。

**Runtime 以外的对象在 CPU 上保存数据。** 模型参数、INP 数据、工况和已发布结果的 Tensor 均在 CPU。执行设备作为结果元数据保存；工作线程按 Runtime 所在设备准备临时计算张量。 Parameters 的构造、设置和查询逐字段执行 CPU 转换与 `clone()`，保留输入计算图。Runtime 在创建和几何准备阶段将计算数据复制到目标设备。同一套 Runtime 的坐标、材料、积分规则、曲面、索引和工况计算值使用同一设备。Assembly 在构建前统一解析设备别名。本体登记时使用 `runtime->get_device()`，查询时通过 `resolve_device()` 解析传入的设备名。可写和只读的 `get_runtime()` 都使用设备表的 `at()`，查询不触发构建。PartRuntime 保存目标设备上的参考计算快照。

**Parameters 仅作为模型输入，数值计算统一读取 Runtime。** `set_parameters()` 保存下一次更新的输入，既有运行数据保持原值。先创建轻量 Runtime，再分配自由度，最后准备几何。PartRuntime 创建时就生成升阶中点坐标，InstanceRuntime 以完整节点表计算所需的自由度数。坐标区间、掩码、映射、约束依赖和几何缓存均由 Runtime 持有。自由度激活和消元统一覆写 `ComponentRuntime::set_required_DoFs(mask)`。编号只能依赖轻量 Runtime 已具备的目标定义、连接表和坐标区间。能量、力、切线、本构及约束求值使用已准备的 Runtime 和本次调用的位移。输入查询可返回参数副本；每次重建均使用当前模型输入。运行数据的复制保留自动微分关系，沿输入 → Parameters → Runtime → 计算结果回传梯度。

**仅 `Assembly::build_runtimes(devices)` 公开 Runtime 构建功能。** 组件的 `create_runtime` 由直接上级调用，具体类用私有方法覆写。不得额外提供单个组件的构建接口。测试也通过装配构建运行态。工作线程从已准备的 AssemblyRuntime 复制求解状态。

`Runtime::initialize()` 是编号后的内部无参初始化协议。装配直属组件创建后绑定装配弱引用，`build_dofs()` 和 `initialize()` 从已绑定的运行态解析目标，`set_required_DoFs(mask)` 仅接收待修改的掩码。单元和曲面在创建时接收参考节点张量，初始化时直接使用。

含 Tensor 的具体 Parameters 在复制构造和复制赋值时都要保留计算图并分配独立存储。移动操作转移张量句柄。可选字段在复制前后保持相同的定义状态。复制工况的共享指针只共享只读记录，写入结果时通过 `detached_copy()` 冻结载荷参数。

载荷的模型参数与当前工况值分别保存。本体通过 `create_runtime(device)` 登记轻量快照，并传入只读目标定义和保留计算图的工作参数副本。自由度编号和几何准备只访问同一棵 Runtime 树。载荷 Runtime 在 `initialize()` 中使用创建时保存的参数准备载荷几何及初始值。载荷 Runtime 的 `set_work_condition(load_parameters)` 先检查类型与数值，再将当前工况值按 Jacobian 列顺序写入一维 `m_parameter_values`。单个标量也保留长度为 1 的维度。工况加载通过 Runtime 更新计算值，模型 Parameters 保持原值；插值沿用已有公式，输入 Tensor 先复制再参与准备过程。

**Runtime 类与所属模型类定义在同一个头文件，非内联实现放在同一个源文件。** 例如 `Element3D` 与 `Element3DRuntime` 同属 `element_3d.h/.cpp`，`Assembly` 与 `AssemblyRuntime` 同属 `assembly.h/.cpp`。模型通过 `get_runtime()` 提供明确的计算入口，数值方法直接调用 Runtime。`Component` 描述输入管理与更新协议，`ComponentRuntime` 描述自由度与计算运行协议，`EnergyProvider` 继承后者。

组件体系使用普通继承。本体、定义、参数、运行时分别继承对应的领域基类。例如 `Pressure` 直接继承 `BaseLoad`，另三个类型分别继承 `LoadDefinition`、`LoadParameters` 和 `BaseLoadRuntime`。装配通过 `std::shared_ptr<BaseLoad>` 存放各类载荷。

本体在类内显式声明 `Definition`、`Parameters`、`Runtime`，每个记录通过 `using Model` 声明所属本体。异构组件的定义基类直接声明公共纯虚函数 `create_component()`，具体定义在覆写中创建本体，返回领域基类共享指针。载荷定义只创建本体，初始工作参数通过 `set_parameters()` 设置。通过领域基类访问不同组件时使用虚函数。具体本体的 `get_runtime(device)` 返回具体运行时引用，需要跨重建持有时使用 `get_shared_runtime(device)`。

共享定义保留原节点，可复制的按值定义在建树时复制到本体持有的存储。自定义的不可复制定义通过共享指针建树。构造函数按定义创建子本体，父节点以 `shared_ptr` 持有子节点，每个本体保活自己的定义。Controller 每次求解都从定义重建完整 Assembly，随后调用一次 `bind_parents()`，从根到叶绑定直接父本体的弱指针。只有根节点 Assembly 提供 `bind_parents()`。子组件在 `bind_parent(p_parent)` 中保存直接父节点的弱指针，再依次绑定自己的子节点。每个子本体用 `get_parent().lock()` 查询直接父本体，根节点或已销毁的父节点返回空。异构集合使用领域基类指针。父 Runtime 持有直接子 Runtime 的共享指针，与子本体共享同一设备快照。组件之间的父向引用及跨分支引用只保存 `weak_ptr`，例如实例到 Part、压力到曲面。使用前调用 `lock()` 并检查结果，在整个访问期间保持强引用有效。禁止从临时强引用中取出裸引用后跨语句访问。Runtime 按值保存自己的计算数据。

## 第一版的适用范围

第一版直接移植已有 Python 静力内核时，原名和调用关系优先。形参使用 `p_`，数据成员使用 `m_`，当前对象的非静态成员使用 `this->`。下表的通用大小写与语义命名规则用于新增标识符。头文件的声明分组和 `private` 数据成员在前的规则同样适用于移植代码。辅助函数归属规则用于新增辅助函数，已有 Python 方法保留在原类中。C API 的调用方式见 [C 接口](CAPI.md)。详见[第一版迁移要求](CPP_MIGRATION_REQUIREMENTS.md)。

已确认的类型更名同样遵循下表，具体映射见迁移要求；存档类型标识保留 Python 原名。`FEAController`、`SingleDoFJoint`、`SparseLU` 明确保留现有缩写拼写。`Element3D` 和 `C3D4` 等类型中的维度或单元型号也保留专业记法。

## 命名

注册具名对象的 `add_*` 接口统一先传实体或数据，再传可选的注册名称。例如 `part.add_node_set({0, 1, 2}, "base")`。省略名称时，在当前集合内自动选择首个未使用的编号，并返回实际名称。引用已有对象的名称属于实体数据，例如曲面组中的单元块名。

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| C++ 类、结构体、枚举类型、类型别名 | `PascalCase`，缩写按一个单词处理 | `TensorView`、`DofIndex` |
| 命名空间、文件基本名 | `snake_case`，配对的头文件和源文件同名 | `torchfea::detail`、`tensor_view.h`、`tensor_view.cpp` |
| 函数、方法 | `snake_case`，动作写明动词，简单查询可直接用名词 | `replace_values`、`node_count`、`is_empty` |
| 具名形参 | `p_` 加语义名称，适用于声明、定义、构造函数、lambda 和 C 接口 | `p_values`、`p_node_index` |
| 数据成员 | `m_` 加语义名称，适用于公有、私有、静态成员和 C 结构体字段 | `m_values`、`m_node_count` |
| 局部变量、命名空间常量、C++ 枚举值 | `snake_case`，C++ 枚举使用 `enum class` | `node_index`、`default_rank`、`AccessMode::read_only` |
| C API 业务函数 | 使用 `torchfea_function_类名_方法名`，类名逐字沿用实际 C++ 内核类名，方法名使用 `snake_case` | `FEAController::solve()` 对应 `torchfea_function_FEAController_solve` |
| C API 创建函数 | 使用 `torchfea_create_类名`，类名沿用内核大驼峰拼写 | `torchfea_create_FEAController`、`torchfea_create_PressureParameters` |
| C API 销毁函数 | 使用 `torchfea_destroy_类名`，类名对应返回句柄的所有权类型 | `torchfea_destroy_FEAController`、`torchfea_destroy_LoadParameters` |
| C 类型 | `torchfea_` 加类型名，类型名写成 `snake_case` | `torchfea_status`、`torchfea_registry` |
| C 不透明句柄 | `torchfea_handle_` 加对应类名的 `snake_case` 拼写 | `torchfea_handle_fea_controller`、`torchfea_handle_pressure` |
| C 选项类型及默认值函数 | 结构体按 C 类型命名，获取默认值按业务函数命名 | `torchfea_static_options`、`torchfea_function_StaticOptions_get_defaults` |
| 宏、C 枚举常量 | `TORCHFEA_` 加大写下划线名称 | `TORCHFEA_API`、`TORCHFEA_OK` |

计数用 `_count`，索引用 `_index`。同一接口中存在多种单位时，把单位写进名称，如 `angle_rad`。循环索引和结构化绑定也使用能辨认对象的名称。声明、定义与参数注释中的名称保持一致。

属性读取统一使用 `get_xxx()`，属性写入统一使用 `set_xxx(...)`，不再用同名函数的空参和带参重载区分读写。例如 `BaseElement::get_density()`、`BaseElement::set_density(...)`。同一属性接受不同输入类型时，保留 `set_xxx` 的重载。该规则同样适用于只读的模型状态属性；容器协议、数学运算和已有特殊方法映射保留其语义命名。

## STL 容器与类型拼写

- 普通集合优先使用 STL。按名称索引单元定义使用 `std::map<std::string, std::shared_ptr<const ElementDefinition>>`。函数签名和成员声明直接使用类型全名。
- 编译期已知类型的中间值使用各自的静态类型。例如先用 `std::vector<torch::Tensor> R_values_list` 收集张量，再用 `const auto R_values = torch::cat(R_values_list, 0);` 接收拼接结果。`c10::IValue` 适用于需要在运行时识别类型的异构数据。
- `std::map` 按键排序。Python 基准依赖注册顺序或调用方指定顺序时，用 `std::vector` 记录该顺序，再按名称从 map 取值。读取已有键使用 `at()` 或 `find()`，允许新增或替换键值时使用 `insert_or_assign()`。

## 文件与依赖

| 路径 | 职责 |
| --- | --- |
| `include/torchfea.h` | 对外发布的 C 头文件，可由 C 和 C++ 调用方独立包含 |
| `src/torchfea.cpp` | 实现 C 入口，负责参数转换、句柄生命周期和异常转换 |
| `cpp/include/torchfea/`、`cpp/src/` | 基于公开 C API 的 C++ 包装，使用 `torchfea::cpp` 命名空间，不包含内核私有头文件 |
| `python/torchfea/` | 基于 `ctypes` 的 Python 包装，统一声明 C 函数原型并管理句柄、Tensor 引用和回调 |
| `src/include/<模块>/` | 私有 C++ 声明。跨模块共享的数据类型放在 `src/include/types/` 下 |
| `src/kernel/<模块>/` | C++ 实现，按私有头文件的相对路径组织 |
| `tests/c/` | 只使用公开头文件和共享库的 C99 测试 |
| `tests/cpp/` | C++ 测试文件，命名为 `test_<主题>.cpp` |

- 目录按组件归属组织，并在 `src/include/` 与 `src/kernel/` 中保持对应。`part/` 保存 Part、单元、面单元和材料，`assembly/` 保存 Assembly、AssemblyRuntime、实例、参考点和装配条件。实体单元放在 `part/elements/dimension3/`，面单元在其 `surfaces/` 子目录，本构材料在 `part/elements/materials/`。载荷、约束和边界条件分别使用 `assembly/loads/`、`assembly/constraints/` 和 `assembly/boundarys/`。同一类别的公开基类放在该目录的 `base.h`，每个具体类型使用独立的同名头文件和源文件。
- Part 与 Assembly 共用的 `Component` 和 `EnergyProvider` 协议分别位于 `src/include/component.h`、`src/include/energy_provider.h`，对应的非内联实现放在 `src/kernel/`。
- 单元公共基类保留维度无关的抽象协议。运动学、几何映射、积分、本构调用及其 Runtime 按单元维度归属；三维实体的共享计算放在 `Element3D` 和 `Element3DRuntime` 中。
- 参考面单元沿用 `BaseSurface`、`T3`、`T6`、`Q4`、`Q8` 分层，由命名曲面的 SurfaceRuntime 持有，载荷通过 `weak_ptr<const BaseSurfaceRuntime>` 只读访问。通用参考几何和积分缓存归入 `BaseSurfaceRuntime`，实例放置、全局索引偏移及接触求解状态按各自上下文维护。内部共享缓存的只读借用与外部 Tensor 查询的副本隔离分别遵循各自接口契约。
- 模型类与共享协议按类型组织头文件，Runtime 遵循与所属模型同文件的约定。例如，`src/include/part/part.h` 的非内联实现放在 `src/kernel/part/part.cpp`。只服务于一个类的辅助类型可放在该类的 `private` 区。
- 每个实现文件首先包含自身对应的头文件。随后依次包含项目内头文件、LibTorch 等第三方头文件和标准库头文件，各组之间留一空行。私有头文件从 `src/include/` 根目录引用，如 `#include "part/part.h"`。
- 头文件直接包含其声明所需的依赖。仅在实现中使用的依赖放进 `.cpp`。私有头文件使用 `#pragma once`，公开 C 头文件使用 `TORCHFEA_H` 宏保护。
- 内核代码位于 `torchfea` 命名空间，跨文件复用的实现细节放在 `torchfea::detail`。仅在单个 `.cpp` 使用的自由函数和类型放在匿名命名空间。头文件使用限定名称，避免 `using namespace` 影响包含方。

## 声明与排版

- 每级缩进 4 个空格。命名空间、类型、函数和控制语句的左花括号独占一行。控制语句即使只有一条语句也保留花括号。长参数列表在逗号后换行，续行缩进一级。
- 每条声明只引入一个变量。指针和引用符号紧邻声明名，如 `const torch::Tensor &p_values`。只读借用使用 `const T &`，只读成员函数加 `const`。单参数转换构造函数默认写 `explicit`，覆写虚函数写 `override`。
- 纯数据及其简单查询使用 `struct`。需要维护不变量或管理资源时使用 `class`。成员默认值优先在声明处给出。
- **访问当前对象的非静态成员时，必须显式写 `this->`。** 读取或写入数据成员写作 `this->m_values`，调用成员函数写作 `this->node_count()`。构造函数初始化列表中，被初始化的成员按 C++ 语法直接写成员名，如 `m_values(std::move(p_values))`。
- 内核用 RAII 对象管理资源。函数产生单项结果时按值返回，多项相关结果使用有名字段的结构体。调用方必须检查的结果可标记 `[[nodiscard]]`。

## 只读与编译期求值

- **能用 `const` 就用 `const`。** 初始化后只读的局部变量声明为 `const` 或 `const auto`。形参只读借用时使用 `const T &` 或 `const T *`。只读的按值形参可在函数定义中加 `const`。只读成员函数声明为 `const`。在保留类原有赋值和移动语义的前提下，构造后固定的数据成员也声明为 `const`。
- 组件协议由领域基类显式声明。例如，材料通过 `MaterialsBase::get_runtime()` 获取材料运行态，并私有覆写 `create_runtime(device)` 准备本构数据。材料与曲面直接使用 `Runtime` 作为运行态基类。需要声明或激活自由度的组件使用 `ComponentRuntime`。
- **能在编译期确定的量和选择，就在编译期确定。** 固定维数、索引表和其他常量表达式使用 `constexpr`，类共享常量使用 `static constexpr`。适合常量求值的纯函数声明为 `constexpr`，需要编译期结果时用 `constexpr` 接收。模板中由类型或模板实参决定的分支使用 `if constexpr`，编译期可验证的约束使用 `static_assert`。
- 单元类型固定的节点数、面数、面节点表、形函数系数和积分表使用 `constexpr` 基础类型及 STL 数组。固定次数的积分表生成循环、积分点处的形函数值及自然坐标导数在编译期求值，并以 `constexpr` 表保存。Tensor 计算入口负责复制预计算表；依赖模型节点坐标的雅可比、物理坐标梯度及积分权重在 Runtime 构造时建立并保留计算图。
- 第一版移植时，按 Python 基准的赋值、调用和语句顺序应用上述规则。由输入 Tensor 决定的形状、dtype、device 和可微参数在运行时取得。只读 Tensor 可以使用 `const` 并参与自动微分，原地写入的 Tensor 或视图须保留写入语义。

## 头文件与源文件的固定顺序

头文件从上到下依次放置 `#pragma once`、项目头文件、第三方头文件、标准库头文件，然后进入命名空间。各 include 组以空行分隔，组内按路径排序。平台宏控制的 include 保持在对应条件块内。

组件头文件先写前置声明和共用的辅助类型，再按 **Parameters → Definition → Runtime → 本体** 声明四种类型。Definition 可以按值持有已经完整声明的 Parameters，本体通过类内类型别名列明其余三个类型。同一文件同时提供领域基类和具体组件时，先排完基类，再排具体组件。其他模块先声明被依赖的类型，再声明使用它们的类型。

类内按 `public`、`protected`、`private` 排列，省略空区。签名依赖的私有嵌套类型可以在首次使用前单独声明。每个访问区按下表排列。

| 顺序 | 内容 |
| --- | --- |
| 1 | 嵌套类型、类型别名、依赖这些类型的编译期检查 |
| 2 | 数据成员与具名常量。保留数据成员的相对声明顺序，以保持初始化和析构顺序 |
| 3 | 生命周期函数。依次放构造（含继承、拷贝、移动构造）、赋值、析构 |
| 4 | 属性查询与设置。同一属性的读写放在一起，查询在前，同名重载相邻 |
| 5 | 业务操作与辅助函数。按职责分组，同名重载相邻 |
| 6 | 友元声明 |

`private` 区的数据成员放在私有构造函数、操作和辅助函数之前。函数组之间留一空行；声明的说明、参数注释和返回值注释随声明一起移动。

源文件先包含对应头文件，再按项目、第三方和标准库分组。文件内辅助类型和函数按依赖顺序放在使用处之前。对外的函数定义按对应头文件的类型和声明顺序排列，重载相邻。条件编译块及具有初始化依赖的静态数据保留各自的边界和顺序。示例和测试按同样的 include 规则组织，局部辅助代码在调用入口前定义。

- 只有一个调用点的短辅助函数和转发函数直接合并到调用处。保留公开接口、多态扩展点和具有独立职责的算法步骤。
- 仅供本类实现使用的辅助函数，凡需读取或修改对象状态，均声明为私有成员函数，通过 `this->` 访问成员。只读状态的辅助函数加 `const`。仅依赖显式参数的辅助函数直接定义在对应 `.cpp` 的匿名命名空间中，作为自由函数使用。

## Tensor 签名

内核接口统一拼写 `torch::Tensor`。根据函数对输入和结果的使用方式选择签名。

| 意图 | 签名写法 | 调用约定 |
| --- | --- | --- |
| 本次调用只读 | `const torch::Tensor &p_values` | 实现及其创建的视图均须遵守只读约定 |
| 原地修改调用方数据 | `torch::Tensor &p_values` | 名称体现修改动作，注释标明被修改的参数 |
| 对象需要保留共享 Tensor | `torch::Tensor p_values` | 按值接收句柄，可用 `std::move(p_values)` 存入成员 |
| 构造参数结构体 | 各字段使用 `const torch::Tensor &p_value` | 逐字段 `clone()` 保存独立存储，保留自动微分关系 |
| 设置组件参数 | `const ComponentParameters &p_parameters` | 检查具体类型后，调用结构体的按字段 `clone()` |
| 查询组件参数 | 按值返回具体 Parameters 结构体 | 返回字段独立的 `clone()` 副本 |
| 交付 Tensor 结果 | 返回 `torch::Tensor` | 注明结果是独立存储还是与输入或成员共享存储 |

复制 Tensor 句柄会共享底层存储。`const` 引用表达本次调用的只读承诺，其他别名仍可修改数据。接口承诺独立副本时应显式复制数据，例如使用 `clone()`。

## 头文件注释

采用 Google C++ 风格，从调用方的角度用英文说明接口契约。排版沿用 cpgeo 的 `src/include/utils/conjugate_gradient.h` 和 `src/include/cpgeo/cpgeo.h`：函数声明上方使用连续的 `///`，首句说明函数做什么，随后空一行 `///`，再列参数和返回值。该规则适用于所有访问区、构造函数、重载、覆写和仅在头文件中定义的函数。

- **逐个标明形参名。** 按声明顺序，为每个具名形参写一条 `@param[in] p_name`、`@param[out] p_name` 或 `@param[in,out] p_name`。名称须与签名逐字一致，保留 `p_`。说明变量代表什么，以及调用方需要知道的取值范围、单位、默认值或空值的含义。模板参数用 `@tparam T` 逐个说明。
- **说明结果和副作用。** 非 `void` 函数使用 `@return`。返回多个值时，按实际顺序写出每项的名称与含义。构造函数、析构函数和 `void` 函数省略 `@return`。会修改实参、保存借用引用或在特定条件下抛异常的接口，写明影响、寿命或异常条件。
- **说明类型和成员变量。** 类及结构体声明前说明其职责。每个数据成员（含私有、静态成员）和具名常量均在声明旁用英文说明含义。变量名由紧邻的声明给出，说明中另行引用时使用完整的 `m_` 名称。枚举项说明其所代表的状态。Tensor 的参数、返回值及成员按实际约定注明各轴含义、dtype、device、索引基准、共享存储或计算图关系。
- 修改签名、变量名、返回顺序或所有权时，同步修改对应声明的注释。仅在源文件中出现的函数将接口注释放在定义处。

```cpp
/// Maps local node indices to global degrees of freedom.
class DofMap
{
public:
    /// Writes the global index for each requested node and component.
    ///
    /// @param[in] p_nodes Zero-based local node indices, shape [N], int64.
    /// @param[out] p_indices Receives global indices in node order, shape [N, 3].
    void global_indices(const torch::Tensor &p_nodes, torch::Tensor &p_indices) const;

private:
    /// Global index of the first translational degree of freedom in this block.
    int64_t m_index_start = 0;
};
```

## C 接口

- 公开声明使用 C99 可表达的类型，导出函数标记 `TORCHFEA_API`，在 `#ifdef __cplusplus` 保护下使用 `extern "C"`。LibTorch 类型、STL 类型和 C++ 引用留在私有代码中。
- 通过不透明句柄表示内核对象。每种拥有所有权的句柄提供一个销毁函数。各具体载荷参数返回相同的 `torchfea_handle_load_parameters` 句柄，由 `torchfea_destroy_LoadParameters` 统一销毁。借用视图由其所属对象管理。可能失败的操作返回 `torchfea_status`，结果通过 `p_out_*` 交付。适配层捕获异常并转换为状态码。
- C 接口沿用头文件注释格式。指针形参须说明可空条件、所有权、有效期以及失败时的输出状态。

`example/kernel/` 放直接链接 `torchfea_kernel` 的 C++ 内核示例，`example/c/` 放调用公开 C API 的 C 示例，`example/cpp/` 放 C++ 包装示例，`example/python/` 放 Python ctypes 包装示例。各版本共用 `example/models/` 中的网格。

同一算例在不同调用层的示例必须保持相同的模型、载荷、边界、求解设置、灵敏度设计变量与目标函数、命令行参数和输出格式。修改算例时同步更新各版本。

以下声明片段展示同一套命名和注释在两个边界的写法。

```cpp
namespace torchfea
{
    /// Returns an independent copy of the supplied values.
    ///
    /// @param[in] p_values Source tensor of any shape.
    /// @return Tensor with the same values, dtype and device, in separate storage.
    [[nodiscard]] torch::Tensor copy_values(const torch::Tensor &p_values);
} // namespace torchfea
```

```c
typedef struct torchfea_handle_work_condition torchfea_handle_work_condition;

/// Creates an empty named work condition.
///
/// @param[in] p_name Required nonempty UTF-8 step name, copied during this call.
/// @param[out] p_out_step Required slot. Release with torchfea_destroy_WorkCondition.
///     On failure, a supplied slot contains NULL.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_WorkCondition(
    const char *p_name,
    torchfea_handle_work_condition **p_out_step);
```
