# TorchFEA C++ 编码规范

本规范适用于 TorchFEA 的 LibTorch 内核、对外 C 接口及其 C++ 适配代码。命名和文件布局沿用 cpgeo 的习惯。下文的路径和签名用于示范新代码的写法。

## 本次架构重构

本次重构仅调整架构本身，包括职责划分、接口、数据组织、对象所有权和生命周期。算法沿用重构前的旧实现，保持原有计算公式、求解策略和数值语义，并通过旧实现算例与数值对照验证等价性。算法优化或替换作为独立任务讨论和实施。具体范围见[新内核架构](ARCHITECTURE.md#重构范围)。

组件采用 Definition、Parameters、Runtime 三部分结构，由 `TypedComponent` 统一持有 `m_definition`、`m_parameters`、按设备索引的 `m_runtimes`。持有具体 Runtime 的成员按类型命名，单个对象用 `m_part_runtime` 这样的单数形式，集合用 `m_elements_runtimes` 这样的复数形式。设备归属保存在 Runtime 中，组件用 Runtime 自身的设备作为映射键。模型的 `build_runtimes` 为各设备调用 Runtime 构造函数，全部成功后发布快照。构造函数完成本设备的几何解析、索引与缓存准备。模型类管理输入、提供模型查询并转交更新请求；Runtime 独立准备数据并完成所属组件的计算。能量、力、切线、本构、自由度标记、运动学重建与约束映射方法定义在对应 Runtime 上。Runtime 之间直接引用已准备的运行数据，参与设计灵敏度的复制和缓存保留自动微分关系。职责与更新约定见[组件的共同协议](ARCHITECTURE.md#21-组件的共同协议)。

**Definition 的数据成员统一使用 C++ 基础类型、枚举及 STL 标准数据结构。** 名称使用 `std::string`，拓扑与离散选择使用 `std::vector`、`std::array`、`std::map` 等标准容器；组件、子定义和参数记录的引用使用标准智能指针，并遵循下文的所有权约定。该规则同样适用于 `AssemblyDefinition` 及各类具体 Definition。Definition 中不直接存储 `torch::Tensor`、`c10::IValue` 或 Eigen 矩阵等计算类型。连续数值输入放入 Parameters，计算缓存放入 Runtime；Runtime 构造函数按运行设备将 STL 拓扑转换为计算所需的索引 Tensor。

存储类型和布局的调整保留原有数据语义、选择标识、编号约定、节点顺序及积分规则。例如曲面继续用“单元标签集合 + Abaqus 局部面号”定义，面号在内核中沿用零起始约定，面节点连接关系由运行时按单元类型提取。

`m_parameters` 保留为具体 Parameters 结构体，结构体的数据成员全部使用 `torch::Tensor`。模板采用 `TypedComponent<D, P, R, B = Component>`，其中 `P` 表示参数结构体。不同物理量保留具名字段，并逐个说明形状、单位、默认值和广播规则。参数为空的组件使用 `EmptyParameters`，可选 Tensor 字段保留原有未定义值语义。拓扑、名称和离散选择归入 Definition。

参数结构体的构造函数只读接收各 Tensor 输入，逐字段使用 `clone()` 保存。每种 Parameters 提供返回同类型结构体的 `clone()`，按字段复制存储并保留自动微分关系。组件构造和 `set_parameters()` 通过该操作隔离输入，具体 TypedComponent 的 `get_parameters()` 按值返回字段独立的副本。灵敏度求导使用实际传入模型的原始 Tensor 字段。每次构建都通过构造函数得到可直接求值的 Runtime。

**Runtime 以外的对象在 CPU 上保存数据。** 模型参数、INP 数据、工况和已发布结果的 Tensor 均在 CPU。执行设备作为结果元数据保存；工作线程按 Runtime 所在设备准备临时计算张量。 Parameters 的构造、设置和查询逐字段执行 CPU 转换与 `clone()`，保留输入计算图。Runtime 构造函数将所需数据复制到目标 Runtime 设备，同一套 Runtime 的坐标、材料、积分规则、曲面、索引和工况计算值使用同一设备。设备别名在 Runtime 创建时解析为实际设备，后续更新沿用该设备。PartRuntime 保存目标设备上的参考计算快照。

**Parameters 仅作为模型输入，数值计算统一读取 Runtime。** `set_parameters()` 保存下一次更新的输入，既有运行数据保持原值。Runtime 构造函数读取输入，将计算所需 Tensor 复制、转换到目标设备后保存于 Runtime，再建立派生缓存。能量、力、切线、本构及约束求值使用已准备的 Runtime 和本次调用的位移。输入查询可返回参数副本；每次重建均使用当前模型输入。运行数据的复制保留自动微分关系，沿输入 → Parameters → Runtime → 计算结果回传梯度。

载荷的模型参数与当前工况值分别保存。模型的 `build_runtimes(assembly_runtime)` 转交定义和参数，由 Runtime 准备载荷几何及初始值；载荷 Runtime 的 `set_work_condition(load_parameters)` 复制插值后的当前工况值。工况加载通过 Runtime 更新计算值，模型 Parameters 保持原值；插值沿用已有公式，输入 Tensor 先复制再参与准备过程。

**Runtime 类与所属模型类定义在同一个头文件，非内联实现放在同一个源文件。** 例如 `Element3D` 与 `Element3DRuntime` 同属 `element_3d.h/.cpp`，`Assembly` 与 `AssemblyRuntime` 同属 `assembly.h/.cpp`。模型通过 `get_runtime()` 提供明确的计算入口，数值方法直接调用 Runtime。`Component` 描述输入管理与更新协议，`ComponentRuntime` 描述自由度与计算运行协议，`EnergyProvider` 继承后者。

`TypedComponent` 统一实现公共的 `get_runtime()`，分别返回 `R &` 和 `const R &`，并以 `final` 固定访问约定。具体模型直接继承该接口，内部同样调用 `get_runtime()`；多态模型基类保留对应 Runtime 基类的查询声明。该引用可借用至本设备的下一次重建。跨重建持有只读快照时，使用 `model.get_shared_runtime(device)`。

装配配置中的组件定义和参数记录统一使用 `std::unique_ptr<const ...>`。Part 的源单元块使用 `shared_ptr<BaseElement>` 持有，PartDefinition 与 AssemblyDefinition 均采用移动语义；定义在对象构造时传入，构造后仅通过 `get_definition()` 返回 const 引用，参数结构体继续逐字段 `clone()`。InstanceDefinition 直接持有 `shared_ptr<Part>`，实例共享只读 PartRuntime；PartRuntime 使用 `shared_ptr<const BaseElementRuntime>` 持有准备后的参考单元计算对象。父 Runtime 按名称使用 `shared_ptr` 链接子模型在同设备上构建的 Runtime。Solver 将线程设备列表传给 Assembly，由各层模型调用子模型的 `build_runtimes`。Assembly 以 `m_parts` 持有命名 Part 注册表，Controller 分别独占一个 Assembly 和当前 Solver，通过 `get_part(name)` 提供 Part 查询。Assembly 在每次求解前通过 `build_runtimes(devices)` 清空所有设备的运行态，再构建本轮设备树。重建后通过 `get_runtime(device)` 重新取得借用引用；计算所需 Part 由实例直接引用。Controller 先销毁 Solver，再销毁 Assembly，最后释放 Part 注册表；Assembly 内部先释放运行态，再释放装配定义。求解与灵敏度入口保持原有算法；实例位移、力及切线沿用旧实现的坐标变换。AssemblyRuntime 借用所属装配，Assembly 保持地址稳定，实际共享的 Part 和计算快照按生命周期使用 `shared_ptr`；只读借用使用 `const T &` 或 `const T *`。

## 第一版的适用范围

第一版直接移植已有 Python 静力内核时，原名和调用关系优先。形参使用 `p_`，数据成员使用 `m_`，当前对象的非静态成员使用 `this->`。下表的通用大小写与语义命名规则用于新增标识符。头文件的声明分组和 `private` 数据成员在前的规则同样适用于移植代码。辅助函数归属规则用于新增辅助函数，已有 Python 方法保留在原类中。C API 相关目录、命名和示例供后续封装阶段使用。详见[第一版迁移要求](CPP_MIGRATION_REQUIREMENTS.md)。

已确认的类型更名同样遵循下表，具体映射见迁移要求；存档类型标识保留 Python 原名。`FEAController`、`SingleDoFJoint`、`SparseLU` 明确保留现有缩写拼写。`Element3D` 和 `C3D4` 等类型中的维度或单元型号也保留专业记法。

## 命名

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| C++ 类、结构体、枚举类型、类型别名 | `PascalCase`，缩写按一个单词处理 | `TensorView`、`DofIndex` |
| 命名空间、文件基本名 | `snake_case`，配对的头文件和源文件同名 | `torchfea::detail`、`tensor_view.h`、`tensor_view.cpp` |
| 函数、方法 | `snake_case`，动作写明动词，简单查询可直接用名词 | `replace_values`、`node_count`、`is_empty` |
| 具名形参 | `p_` 加语义名称，适用于声明、定义、构造函数、lambda 和 C 接口 | `p_values`、`p_node_index` |
| 数据成员 | `m_` 加语义名称，适用于公有、私有、静态成员和 C 结构体字段 | `m_values`、`m_node_count` |
| 局部变量、命名空间常量、C++ 枚举值 | `snake_case`，C++ 枚举使用 `enum class` | `node_index`、`default_rank`、`AccessMode::read_only` |
| C API 业务函数 | 使用 `torchfea_function_类名_方法名`，类名逐字沿用实际 C++ 内核类名，方法名使用 `snake_case` | `NodeSet::node_count()` 对应 `torchfea_function_NodeSet_node_count` |
| C API 创建函数 | 使用 `torchfea_create_` 加句柄对应类名的 `snake_case` 拼写 | `torchfea_create_fea_controller`、`torchfea_create_pressure` |
| C API 销毁函数 | 使用 `torchfea_destroy_` 加句柄对应类名的 `snake_case` 拼写 | `torchfea_destroy_fea_controller`、`torchfea_destroy_pressure` |
| C 类型 | `torchfea_` 加类型名，类型名写成 `snake_case` | `torchfea_status`、`torchfea_registry` |
| C 不透明句柄 | `torchfea_handle_` 加对应类名的 `snake_case` 拼写 | `torchfea_handle_fea_controller`、`torchfea_handle_pressure` |
| C 选项类型及默认值函数 | 类型使用 `torchfea_options_` 加选项名称，默认值函数使用同一前缀并以 `_default` 结尾 | `torchfea_options_static`、`torchfea_options_static_default` |
| 宏、C 枚举常量 | `TORCHFEA_` 加大写下划线名称 | `TORCHFEA_API`、`TORCHFEA_OK` |

计数用 `_count`，索引用 `_index`。同一接口中存在多种单位时，把单位写进名称，如 `angle_rad`。循环索引和结构化绑定也使用能辨认对象的名称。声明、定义与参数注释中的名称保持一致。

属性读取统一使用 `get_xxx()`，属性写入统一使用 `set_xxx(...)`，不再用同名函数的空参和带参重载区分读写。例如 `BaseElement::get_density()`、`BaseElement::set_density(...)`。同一属性接受不同输入类型时，保留 `set_xxx` 的重载。该规则同样适用于只读的模型状态属性；容器协议、数学运算和已有特殊方法映射保留其语义命名。

## STL 容器与类型拼写

- 普通集合优先使用 STL。按名称查找对象时直接写出键和值的类型，如 `std::map<std::string, std::shared_ptr<MaterialsBase>>`。函数签名、成员声明和实现中直接使用标准类型，省去仅为缩短拼写而引入的 `using` 或 `typedef`。名称与用途由变量名和接口注释表达。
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
| `tests/cpp/` | C++ 测试文件，命名为 `test_<主题>.cpp` |

- 目录按组件归属组织，并在 `src/include/` 与 `src/kernel/` 中保持对应。`part/` 保存 Part、单元、面单元和材料，`assembly/` 保存 Assembly、AssemblyRuntime、实例、参考点和装配条件。实体单元放在 `part/elements/dimension3/`，面单元在其 `surfaces/` 子目录，本构材料在 `part/elements/materials/`。载荷、约束和边界条件分别使用 `assembly/loads/`、`assembly/constraints/` 和 `assembly/boundarys/`。同一类别的公开基类放在该目录的 `base.h`，每个具体类型使用独立的同名头文件和源文件。
- Part 与 Assembly 共用的 `Component`、`TypedComponent` 和 `EnergyProvider` 协议分别位于 `src/include/component.h`、`src/include/energy_provider.h`，对应的非内联实现放在 `src/kernel/`。
- 单元公共基类保留维度无关的抽象协议。运动学、几何映射、积分、本构调用及其 Runtime 按单元维度归属；三维实体计算放在 `Element3D` 和 `Element3DRuntime` 中。
- 参考面单元沿用 `BaseSurface`、`T3`、`T6`、`Q4`、`Q8` 分层，由 Part 持有并通过 `shared_ptr<const SurfaceRuntime>` 只读共享。通用参考几何和积分缓存归入 `SurfaceRuntime`，实例放置、全局索引偏移及接触求解状态按各自上下文维护。内部共享缓存的只读借用与外部 Tensor 查询的副本隔离分别遵循各自接口契约。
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
- 模板接口由所属类型显式提供，避免使用 C++20 的 `requires` 子句和表达式探测成员函数。例如，材料的 `build_runtimes()` 由 `TypedMaterial` 提供。
- **能在编译期确定的量和选择，就在编译期确定。** 固定维数、索引表和其他常量表达式使用 `constexpr`，类共享常量使用 `static constexpr`。适合常量求值的纯函数声明为 `constexpr`，需要编译期结果时用 `constexpr` 接收。模板中由类型或模板实参决定的分支使用 `if constexpr`，编译期可验证的约束使用 `static_assert`。
- 单元类型固定的节点数、面数、面节点表、形函数系数和积分表使用 `constexpr` 基础类型及 STL 数组。固定次数的积分表生成循环、积分点处的形函数值及自然坐标导数在编译期求值，并以 `constexpr` 表保存。Tensor 计算入口负责复制预计算表；依赖模型节点坐标的雅可比、物理坐标梯度及积分权重在 Runtime 构造时建立并保留计算图。
- 第一版移植时，按 Python 基准的赋值、调用和语句顺序应用上述规则。由输入 Tensor 决定的形状、dtype、device 和可微参数在运行时取得。只读 Tensor 可以使用 `const` 并参与自动微分，原地写入的 Tensor 或视图须保留写入语义。

## 类头文件的声明顺序

- 所有类按 `public`、`protected`、`private` 排列访问区，省略空区。每个区内的函数依次按生命周期（构造、拷贝、移动、赋值、析构）、属性访问（查询、设置）、业务操作分组，组间留一空行。同一职责的函数连续声明，同名重载相邻，同一属性的读写接口相邻。
- **`private` 区先声明数据成员，再声明私有成员函数。** 如果数据成员依赖类内定义的类型，先给出所需的嵌套类型或类型别名。数据成员之间保留初始化所需的声明顺序。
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
- 通过不透明句柄表示内核对象。创建和销毁函数成对提供，如 `torchfea_create_model` 和 `torchfea_destroy_model`。选项类型和默认值函数统一使用 `torchfea_options_` 前缀。可能失败的操作返回 `torchfea_status`，结果通过 `p_out_*` 交付。适配层捕获异常并转换为状态码。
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
typedef struct torchfea_handle_model torchfea_handle_model;

/// Creates an empty model.
///
/// @param[out] p_out_model Required output slot. On success, release the model
///     with torchfea_destroy_model. On failure, a supplied slot contains NULL.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_model(torchfea_handle_model **p_out_model);
```
