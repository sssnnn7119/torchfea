# 拓扑建模模组设计

**状态为 C++ 第一版设计稿，尚未实现。** 本文以 `develop` 的 `6633f9c` 为基线。文中的新增文件、接口和测试均为实施计划。

[文件与构建](#2-文件与编译边界) · [类结构](#3-类结构与所有权) · [方法调用](#4-接口与调用关系) · [密度比例](#5-逐高斯点密度与材料响应) · [二阶导数](#6-形函数二阶导数) · [空单元惩罚](#7-空单元惩罚) · [灵敏度](#8-灵敏度与多工况) · [验收](#9-实施顺序与验收)

第一版解决两个问题。给定每个高斯点的相对密度，控制指定材料在该点的响应。给定每个高斯点的惩罚系数，用 `FSkew` 稳定低密度区域。两项功能可以单独使用，也可以同时使用。

**拓扑代码只在 `modules/topology/` 下实现。** 内核提供通用的实体单元扩展接口和形函数二阶导数。模组依赖内核，内核可以单独编译。启用模组时，共用现有 TorchFEA 动态库。第一版供仓库内 C++ 程序和测试直接链接，不增加 C API、Python 绑定、独立动态库或运行时插件加载器。

## 1. 从一个单元块看使用方式

假设夹爪的 `body` 块有两个叠加材料 `rubber` 和 `fiber`。设计变量只改变橡胶，纤维保持原本的响应。空域惩罚作用在整个单元块，每个积分点只计一次。

```text
Part "gripper"
└── Element3D "body"
    ├── NeoHookeanLnJ "rubber"
    ├── LinearElastic "fiber"
    └── SolidExtension                         内核知道的接口
        └── TopologyModel                      该接口的实际对象
            ├── MaterialField "matrix"         目标材料为 rubber
            └── FSkewPenalty                   独立的附加内能
```

`SolidExtension` 和 `TopologyModel` 是同一个对象的基类与具体类。单元只持有一个可空的扩展指针。第一版每块最多一个扩展，`TopologyModel` 内可有多个具名材料场和一个可选的空域惩罚。没有任何拓扑组件时沿用原有路径。

### 建模示例

以下为拟定接口。`block` 是已定义材料的实体单元定义，`rho`、`penalty` 为该块上形状 `[E,Q]` 的 Tensor。示例选择 RAMP 插值，`p = 8`，最小响应比例为 `1e-7`。

```cpp
using namespace torchfea;
using namespace torchfea::topology;

TopologyModelDefinition model;
model.add_material_field(
    MaterialFieldDefinition(
        "rubber", Interpolation::RAMP,
        MaterialFieldParameters(rho, torch::tensor(8., torch::kDouble),
                                torch::tensor(1.e-7, torch::kDouble))),
    "matrix");
model.set_void_penalty(FSkewPenaltyDefinition(FSkewPenaltyParameters(penalty)));
block.set_extension(std::move(model));
part.add_element(std::move(block), "body");
```

`add_material_field(p_definition, p_name = {})` 先传定义值，名称可省略，沿用 `ComponentDefinition::_add` 生成 `MaterialField_0` 等名称。`"matrix"` 是场名，`"rubber"` 是同一单元块已有的材料名。单一槽位使用 `set_extension` 和 `set_void_penalty`，无需再起名。定义阶段完成配置，构建本体后只通过 `set_parameters` 修改工作值。

## 2. 文件与编译边界

### 2.1 计划新增文件

```text
modules/topology/
├── CMakeLists.txt
├── include/torchfea/topology/
│   ├── topology_model.h
│   ├── material_field.h
│   ├── interpolation.h
│   └── void_penalty/
│       └── fskew.h
├── src/
│   ├── topology_model.cpp
│   ├── material_field.cpp
│   ├── interpolation.cpp
│   └── void_penalty/
│       └── fskew.cpp
└── tests/
    ├── test_material_field.cpp
    ├── test_fskew.cpp
    └── test_topology_sensitivity.cpp

src/include/part/elements/dimension3/solid_extension.h
src/kernel/part/elements/dimension3/solid_extension.cpp
tests/cpp/test_solid_hessian.cpp
example/kernel/topology_test.cpp
```

`topology_model` 管理子组件、名称解析和响应组合。`material_field` 保存材料选择及密度参数。`interpolation` 只提供枚举与可微张量函数。`void_penalty/fskew` 实现空域惩罚。第一版只有一种空域惩罚，直接持有具体类，无需单独建立一套空基类。示例只演示 C++ 建模、求解和灵敏度，断言集中在测试文件。

### 2.2 计划修改的现有文件

下表中的 `dimension3/` 指 `src/include/part/elements/dimension3/` 与 `src/kernel/part/elements/dimension3/` 下的对应文件。

| 文件 | 修改边界 |
| --- | --- |
| [根 CMakeLists.txt](../CMakeLists.txt) | 增加开关、子目录、链接目标、独立的二阶导数测试和模组示例 |
| [dimension3/element_3d.h](../src/include/part/elements/dimension3/element_3d.h) 与 [element_3d.cpp](../src/kernel/part/elements/dimension3/element_3d.cpp) | 管理通用扩展的定义、本体和 Runtime。提供参考坐标 Hessian，在材料求和及单元局部贡献归并前调用扩展 |
| `dimension3/{c3d4,c3d6,c3d8,c3d10,c3d15,c3d20}.h` | 在现有 `create_runtime` 创建共享对象后，统一关联扩展 Runtime |
| 上述六个单元的 `.cpp` | 在 `quadrature()` 中复用现有多项式系数和积分点，生成自然坐标二阶导数表 |
| [part.cpp](../src/kernel/part/part.cpp) | `_convert_linear_to_quadratic_elements` 同步保留通用扩展定义，块名及行顺序不变 |
| [serialization/definition.cpp](../src/kernel/serialization/definition.cpp) 与 [inp/export.cpp](../src/kernel/inp/export.cpp) | 识别未支持的通用扩展，明确拒绝会丢失物理贡献的导出，错误包含块名 |

现有 `MaterialsBase` 及具体材料、`Instance`、`Assembly`、`WorkCondition`、静力求解器和灵敏度分析器均沿用当前接口。范围外的功能包括 B 样条场生成、过滤与投影、自动更新设计变量、OC/MMA、拓扑专用归档和语言绑定。第一版普通模型的读写格式保持不变。已有扩展的模型须由 C++ 建模代码重建，`.tres` 仍只保存工况结果。

### 2.3 源码独立，二进制合并

```mermaid
flowchart LR
    T[torchfea_topology_objects] -->|依赖| K[torchfea_kernel STATIC]
    S[torchfea_topology STATIC] -->|打包同一批对象| T
    E[C++ 示例与模组测试] --> S
    D[torchfea_capi SHARED] -->|启用时加入对象文件| T
    D --> K
```

- 根目录在 `torchfea_kernel` 配置完成后声明 `TORCHFEA_ENABLE_TOPOLOGY`，建议默认 `ON`。关闭时跳过模组源码、模组测试和示例。内核中的通用扩展协议始终一致，避免编译开关改变类布局。
- 子目录用 `OBJECT` 目标编译一次，再以 `STATIC` 目标供 C++ 调用者链接。静态目标公开模组头文件目录和 `torchfea_kernel` 依赖。对象目标启用 PIC、C++20，沿用内核的 LibTorch ABI 与 MSVC 编译选项。
- 当 `torchfea_capi` 存在时，根目录通过 `target_sources(torchfea_capi PRIVATE $<TARGET_OBJECTS:torchfea_topology_objects>)` 添加同一批对象。只链接未被引用的静态归档，链接器可能根本不抽取其中的对象。共享库不再重复链接模组静态归档。
- 保留原有导出范围。无公开入口时，链接器仍可能裁剪不可达函数。第一版不承诺从已安装的 C SDK 调用拓扑功能，也不靠静态注册副作用验证集成。`TORCHFEA_BUILD_CAPI=OFF` 时，C++ 示例和测试仍然能独立使用模组。
- `src/` 下禁止包含 `torchfea/topology/*`，禁止出现针对拓扑类型的 `dynamic_cast`、材料枚举和条件编译。模组代码使用 `torchfea::topology` 命名空间。

## 3. 类结构与所有权

```mermaid
classDiagram
    Component <|-- SolidExtension
    SolidExtension <|-- TopologyModel
    Component <|-- MaterialField
    Component <|-- FSkewPenalty
    Element3D "1" *-- "0..1" SolidExtension : m_extension
    Element3D "1" *-- "1..*" MaterialsBase : m_materials
    TopologyModel "1" *-- "0..*" MaterialField : m_material_fields
    TopologyModel "1" *-- "0..1" FSkewPenalty : m_void_penalty
    MaterialField ..> MaterialsBase : m_material_name
```

### 3.1 类型对照

每行的四个类型在同一头文件里按 Parameters、Definition、Runtime、本体排列。箭头表示直接继承。`TopologyModel` 是内核通用协议的唯一具体实现示例。

| 所在位置 | Parameters | Definition | Runtime | 本体 |
| --- | --- | --- | --- | --- |
| 内核通用协议 | `SolidExtensionParameters → EmptyParameters` | `SolidExtensionDefinition → ComponentDefinition` | `SolidExtensionRuntime → Runtime` | `SolidExtension → Component` |
| 模组入口 | `TopologyModelParameters → SolidExtensionParameters` | `TopologyModelDefinition → SolidExtensionDefinition` | `TopologyModelRuntime → SolidExtensionRuntime` | `TopologyModel → SolidExtension` |
| 材料场 | `MaterialFieldParameters → ComponentParameters` | `MaterialFieldDefinition → ComponentDefinition` | `MaterialFieldRuntime → Runtime` | `MaterialField → Component` |
| 空域惩罚 | `FSkewPenaltyParameters → ComponentParameters` | `FSkewPenaltyDefinition → ComponentDefinition` | `FSkewPenaltyRuntime → Runtime` | `FSkewPenalty → Component` |

`TopologyModelParameters` 为空，具体连续输入分别存入两个子组件。`Interpolation` 是 `enum class`，`interpolate` 是普通张量函数。它们没有组件生命周期。

### 3.2 三棵树保持一致

| 父节点 | Definition 持有 | 本体持有 | Runtime 持有 |
| --- | --- | --- | --- |
| `Element3D` | `m_extension_def` | `m_extension` | `m_extension_runtime` |
| `TopologyModel` | `m_material_fields_def` | `m_material_fields` | `m_material_fields_runtime` |
| `TopologyModel` | `m_void_penalty_def` | `m_void_penalty` | `m_void_penalty_runtime` |

- 定义树的子节点用 `shared_ptr<const ...>`，本体和 Runtime 的直接子节点用 `shared_ptr`，具名集合用 `std::map<std::string, ...>`。材料场通过名称关联现有材料，不能再持有一份基础材料。
- 具体本体依次持有 `m_definiition`、`m_parameters`、`m_runtimes`，遵守[现有规范](CODING_RULES.md)。本体设备表和父 Runtime 共享同一子 Runtime。父引用与跨分支引用一律是 `weak_ptr`。运行时关联使用已分配的共享对象，禁止在构造函数内提前取 `weak_from_this()`。
- `Definition::create_component()` 创建本体及直接子本体。通用工厂返回 `shared_ptr<SolidExtension>`。具体子组件返回相应具体类型。初始化工作参数时使用 `detached()` 独立复制，`get_parameters()` 和 `set_parameters()` 使用保留计算图的 `clone()`。
- 本体统一实现 `get_definition()`、`get_parameters()`、`set_parameters()`、`get_runtime(device)`、`get_shared_runtime(device)`、`clear_runtimes()`、`get_parent()`。`get_runtime` 只查表。`bind_parent` 和 `create_runtime` 由父节点调用。工作参数修改后按原流程重建 Runtime。
- 模组不新增自由度。每个设备和单元块创建一份只读运行数据，同一 Part 的实例和同设备的工况共享。Newton 迭代中的位移、内力和切线使用局部变量，禁止写入共享缓存。

## 4. 接口与调用关系

### 4.1 内核只提供一组通用扩展方法

数值计算的接口草案如下。三个方法在 `SolidExtensionRuntime` 中声明，由 `TopologyModelRuntime` 覆写。运行时仅持有对父单元的弱引用，几何数据通过该引用取得。

```cpp
virtual torch::Tensor get_material_factor(const std::string &p_name) const = 0;

virtual torch::Tensor get_additional_energy(const torch::Tensor &p_u) const = 0;

virtual std::pair<torch::Tensor, torch::Tensor> get_additional_response(
    const torch::Tensor &p_u, bool p_tangent) const = 0;
```

| 类 | 方法 | 调用方与约定 |
| --- | --- | --- |
| `Element3DDefinition` | `set_extension(p_definition)`、`get_extension()` | 设置时按具体类型传值并转成只读共享指针，读取允许为空。升阶时复用定义指针，不能切片复制 |
| `Element3D` | `get_extension()`、`bind_parent()`、`clear_runtimes()` | 访问本体，无扩展时报错。递归绑定和清理随已有材料一起完成 |
| `SolidExtensionDefinition` | `create_component() const` | 由 `Element3D` 构造时调用，返回具体扩展本体 |
| `SolidExtension` | `create_runtime(p_parent)` | 六个单元共享 `Element3D` 的受保护构建逻辑。`p_parent` 为指向已创建的 `Element3DRuntime` 的弱引用，设备从父节点取得 |
| `Element3DRuntime` | `get_shape_hessians() const` | 已完成几何初始化后按需计算，返回 `[E,Q,A,3,3]`，不在共享对象中延迟写缓存 |
| `SolidExtensionRuntime` | `initialize()` | 在 `Element3DRuntime::initialize()` 末尾调用，扩展接口重新声明该虚函数并授权 `Element3DRuntime` 访问。父几何已就绪 |
| `SolidExtensionRuntime` | `get_material_factor(p_name) const` | 对一个材料返回与其局部行顺序一致的 `[R,Q]` 系数。未定义 Tensor 表示原样使用 |
| `SolidExtensionRuntime` | `get_additional_energy(p_u) const` | 返回附加内能标量，未定义表示没有附加项 |
| `SolidExtensionRuntime` | `get_additional_response(p_u, p_tangent) const` | 返回局部内力与可选刚度的 Tensor 对。未定义项跳过累加，`p_tangent=false` 时禁止计算刚度 |

`p_u` 沿用单元入口的 Part 局部位移，扩展按该块的 `m_force_indices` 取出 `[E,A,3]`。内力返回 `[E,A,3]`，刚度返回 `[E,A,A,3,3]`，与现有 `blocks[e,a,b,i,k]` 布局一致。只有内核负责 COO 归并、实例旋转、坐标偏移和约束消元。扩展接口不接收工况，不读写 GC。

### 4.2 模组内部的分工

| 类或函数 | 成员与方法 |
| --- | --- |
| `TopologyModelDefinition` | `add_material_field(p_definition, p_name = {})`、`set_void_penalty(p_definition)`、`create_component()` |
| `TopologyModel` | `get_material_field(p_name)`、`get_void_penalty()` 返回具体工作本体引用。两个子树独立设置参数 |
| `TopologyModelRuntime` | `initialize()` 检查材料名和区域，按材料名建立到场 Runtime 的弱引用。实现上表三个计算方法，可通过 `get_material_field(p_name)` 查询场 |
| `MaterialFieldDefinition` | `m_material_name`、`m_interpolation`、`m_parameters`。每个场只针对一个材料 |
| `MaterialFieldParameters` | `m_density`、`m_penalty`、`m_minimum_ratio` 均为 Tensor。`m_penalty` 表示插值参数 `p` |
| `MaterialFieldRuntime` | `initialize()` 按材料行选择密度和参考权重，缓存 `m_density`、`m_material_ratio`。提供 `get_density()`、`get_material_ratio()`、`get_volume_fraction()` |
| `interpolate(p_density, p_interpolation, p_penalty, p_minimum_ratio)` | 纯 Tensor 运算。返回与输入密度同形状的材料系数 |
| `FSkewPenaltyDefinition` | 按值保存 `FSkewPenaltyParameters`，由是否配置该组件决定是否准备二阶数据 |
| `FSkewPenaltyParameters` | `m_penalty_factor` 是独立的逐点空域惩罚系数 |
| `FSkewPenaltyRuntime` | `initialize()` 保存形函数 Hessian 和带权系数。`get_potential_energy(p_u)` 与 `get_force_and_tangent(p_u, p_tangent)` 计算惩罚贡献 |

子 Runtime 的 `initialize()` 由 `TopologyModelRuntime` 依次调用。子节点通过父引用查询单元几何。链路上的 `weak_ptr` 在一次操作开始时 `lock()`，失效立即报错。公开张量查询返回保图副本，内部本构热路径读取缓存，避免每轮 Newton 复制整块系数。

### 4.3 构建与计算顺序

```mermaid
sequenceDiagram
    participant U as C++ 调用方
    participant C as FEAController
    participant S as StaticImplicitSolver
    participant A as Assembly
    participant E as Element3DRuntime
    participant T as TopologyModelRuntime
    U->>C: build_assembly()
    C->>A: 创建本体并调用 bind_parents()
    U->>A: apply_design(assembly, x)
    U->>S: solve(assembly, gc0)
    S->>A: build_runtimes(devices)
    A->>A: 创建各设备子树并分配自由度
    A->>E: 经 PartRuntime 调用 initialize()
    E->>E: 准备参考几何、权重及 COO 映射
    E->>T: initialize()
    T->>T: 按材料分区准备系数
    opt 启用 FSkew
        T->>E: get_shape_hessians()
    end
    loop 每次平衡迭代或线搜索
        S->>E: 经 AssemblyRuntime 和 InstanceRuntime 求响应
        E->>T: get_material_factor(name)
        E->>T: 按请求取附加能量或局部内力和切线
        E-->>S: 沿原装配路径返回结果
    end
```

图中的应用设计参数由 C++ 调用方执行。普通 `controller.solve()` 每次重新构造 Assembly。需要覆盖参数时先取 `controller.build_assembly()`，设置工作值后调用 `controller.get_solver().solve(assembly, gc0)`，防止再次创建本体丢失设计。只有 `Assembly::build_runtimes` 启动整树构建。

## 5. 逐高斯点密度与材料响应

### 5.1 输入与索引

`E` 为具名单元块的单元数，`A` 为每个单元的节点数，`Q` 为实际积分点数，`R` 为目标材料覆盖的单元数。行号从零开始，积分点顺序由原 `quadrature()` 决定。

| 单元 | C3D4 | C3D6 | C3D8 | C3D10 | C3D15 | C3D20 |
| --- | --- | --- | --- | --- | --- | --- |
| `Q` | 1 | 2 | 8 | 4 | 9 | 27 |

- `m_density` 为物理相对密度 $\rho\in[0,1]$。`m_penalty_factor` 为非负系数 $\gamma$。两者接受标量、`[E,1]` 或 `[E,Q]`，统一按块广播。拒绝含义不明确的一维张量、非有限值或越界值。运行时使用匹配设备的 float64。
- `m_penalty` 和 `m_minimum_ratio` 为标量 Tensor。建议默认线性插值和零下限。对 SIMP 要求 $p\ge1$，对 RAMP 要求 $p\ge0$，下限 $0\le\alpha_{\min}<1$。下限为零可能导致刚度奇异，求解器不暗中更改该值。
- 升阶后的积分点数决定最终形状。原 C3D4 的 `[E,1]` 可作为每单元常数广播到 C3D10 的四个点。空间变化场应在升阶后的 `Element3D::get_gaussian_points()` 上重新采样。禁止把旧积分点数组按长度强行重排。
- 材料有分区时，沿用 `m_material_element_indices` 的行顺序，同时选择 `F`、密度和积分权重。输入始终按全块编号，运行时材料场查询返回该材料有效行 `[R,Q]`。未命中的材料保持原响应。拒绝重复场名、重复绑定同一材料、未知材料及空设计区。

### 5.2 物理相对密度与材料系数

$$
g(\rho)=
\begin{cases}
\rho & \mathrm{Linear}\\
\rho^p & \mathrm{SIMP}\\
\dfrac{\rho}{1+p(1-\rho)} & \mathrm{RAMP}
\end{cases}
\qquad
\alpha=\alpha_{\min}+(1-\alpha_{\min})g(\rho).
$$

已有逐点响应比例 $\alpha$ 时选 `Linear` 并设下限为零，直接传入比例即可。此时如果输入已经过惩罚，按该输入求得的均值没有物理体积分数含义。需要同时查询实际体积分数时，应传入物理密度与插值参数。MorphOpt 的夹爪可由外部提供 $\rho=\mathrm{sigmoid}(s)$，再选择 RAMP。`s` 可来自任意保留计算图的映射。

在[单元材料循环](../src/kernel/part/elements/dimension3/element_3d.cpp)里，先调用原材料，再在每个材料自己的行集上缩放，最后执行原有求和或 `index_add`。令 $\alpha$ 只依赖设计变量和参考几何，在当前平衡求解期间与位移无关。

| 计算入口 | 操作 | 系数广播形状 |
| --- | --- | --- |
| `get_strain_energy_density` | $\Psi=\alpha\Psi_0$ | `[R,Q]` |
| `_constitutive` 的一阶 Piola 应力 | $P=\alpha P_0$ | `[R,Q,1,1]` |
| `_constitutive` 请求切线时 | $\mathbb C=\alpha\mathbb C_0$ | `[R,Q,1,1,1,1]` |

例如两个材料重叠时，目标应力为 $\alpha P_{\rm rubber}+P_{\rm fiber}$。保留材料自身的逐点参数功能。材料场不修改基础材料参数、积分权重、外载荷、质量密度或自由度掩码。`BodyForce` 目前输入单位体积力，是否随设计变化由载荷模型另行处理。

`get_volume_fraction()` 在该材料的参考区域计算 $\sum_{eq}\rho_{eq}w_{eq}/\sum_{eq}w_{eq}$，其中 $w$ 已包含参考雅可比行列式。多个场的区域可能重叠，模组不通过相加给出整件体积分数。单独的体积分数目标可直接对设计变量求导，无需位移伴随方程。

## 6. 形函数二阶导数

### 6.1 内核提供参考构型的 Hessian

[现有 `make_shape`](../src/include/part/elements/dimension3/element_3d.h) 从单项式指数、各节点系数及自然积分坐标生成值和一阶导数。新增 `make_shape_hessians` 复用同一份指数表，逐项计算自然二阶导数，同轴系数为 $n_i(n_i-1)$，异轴为 $n_i n_j$。零系数项直接跳过，保留混合偏导。

`SolidQuadrature` 增加 `m_natural_hessians`，存放每种积分规则共用的只读数据 `[Q,A,3,3]`。可用静态数组的只读视图只存六个对称分量，在 `get_shape_hessians()` 展开。`make_rule` 和 `Element3DRuntime::initialize()` 重组积分规则时都必须保留此表。优先编译期计算，C3D20 按分量生成并检查各编译器 constexpr 限制。

未启用惩罚的普通分析只共享自然坐标静态表，不分配逐单元 Hessian 或额外 GPU 缓存。调用者需要时，使用当前参考网格和设备计算物理导数。`FSkewPenaltyRuntime` 在初始化时缓存本次构建的结果。

### 6.2 非仿射几何的坐标变换

沿用内核约定 $J_{ir}=\partial X_i/\partial \xi_r$。令 $B_{ai}=\partial N_a/\partial X_i$ 为现有 `m_gradients`，$\widehat H_{a,rs}$ 为自然坐标 Hessian，$X_{bi}$ 为单元节点的参考坐标。省略单元和积分点下标。

$$
G_{i,rs}=\sum_b X_{bi}\widehat H_{b,rs},
\qquad
H_a=J^{-T}\left(\widehat H_a-\sum_i B_{ai}G_i\right)J^{-1}.
$$

$G_i$ 描述等参几何映射的二阶变化。仅在仿射映射下可以去掉该项。畸变六面体和曲边高次单元必须保留它，才能保证仿射位移场的二阶导数为零。计算过程保留节点坐标到 $J,B,G,H$ 的自动微分路径。

| 特例 | 预期行为 |
| --- | --- |
| 原始 C3D4 | 形函数线性，$H=0$。`FSkew` 对该单元没有稳定化效果，可直接跳过。密度缩放仍有效 |
| C3D4 升阶为 C3D10 | 用升阶后的连接关系和四点积分规则计算，不沿用原块的零 Hessian |
| C3D6、C3D8 | 保留混合偏导，不能仅按单元阶次判断 Hessian 为零 |
| C3D10、C3D15、C3D20 | 同时验证规则几何和移动中间节点后的曲边几何 |

## 7. 空单元惩罚

第一版对照 MorphOpt 的 `src/morphopt/simp/void_elements.py` 中 `SIMPElementFskew`。该项增加内部应变梯度能，使用相同的节点位移，不增加单元自由度。它不能保证任意零密度区域的切线可逆。

### 7.1 定义与离散

以 $u_{aI}$ 表示局部节点位移，$H_{a,ij}$ 表示上一节的参考 Hessian。大写 $I,J$ 是位移分量，小写 $i,j$ 是参考方向。每个积分点计算

$$
T_{Iij}=\sum_a u_{aI}H_{a,ij},
\qquad
S_{Iij}=T_{Iij}-T_{iIj},
\qquad
\Pi_v=\sum_{e,q} w_{eq}\gamma_{eq}\sum_{I,i,j}S_{Iij}^2.
$$

交换的是位移分量与第一个导数方向。交换最后两个导数方向会因 Hessian 对称而错误地得到零。按原能量定义没有额外的 $1/2$。$\gamma$ 的量纲为应力乘长度平方，$w$ 为参考体积权重。

对每个单元，局部内力和一致切线如下，式中省略单元下标。

$$
f^v_{aI}=4\sum_{q,i,j} w_q\gamma_q S_{Iij}H_{a,ij},
$$

$$
K^v_{aI,bJ}=4\sum_q w_q\gamma_q
\left(\delta_{IJ}\sum_{i,j}H_{a,ij}H_{b,ij}
-\sum_j H_{a,Jj}H_{b,Ij}\right).
$$

- `get_potential_energy` 将 $\Pi_v$ 加到积分后的材料能。`get_strain_energy_density` 与 `get_first_piola_stress` 只报告缩放后的本构量，附加能通过惩罚 Runtime 单独查询。
- `Element3DRuntime::_evaluate` 在局部力展平前加 $f^v$，在 `blocks.reshape(...)` 与 `index_add` 合并前加 $K^v$。保持现有内力符号及索引，不再乘一次材料比例或积分权重。
- `m_penalty_factor` 与 $\rho$ 独立。外部可以对同一个设计张量计算两者，也可以只提供其中之一。未配置惩罚时直接跳过。显式输入为零的可微系数仍可能有非零导数，不能按数值全零切断计算图。
- 默认缓存 $H$ 和 $w\gamma$。切线与当前位移无关，但完整块缓存占用 $9EA^2$ 个标量。第一版按请求计算，只有内力请求时不生成切线。以后根据实测再决定是否缓存。

复现 MorphOpt 的平滑惩罚可由调用方使用原始场 $s$ 构造。令 $t=\mathrm{clamp}((-3-s)/3,0,1)$，则 $\gamma=\gamma_{\max}(6t^5-15t^4+10t^3)$。这两个阈值属于调用方策略，模组只接收最终系数。

## 8. 灵敏度与多工况

[StaticSensitivityAnalyzer](../src/kernel/solver/static/sensitivity_analyzer.cpp) 从已收敛工况取得平衡状态，重新创建可微 Assembly，执行 `apply_design` 后重建各设备 Runtime。正向和反向必须使用同一个映射、同一设计点和同一组插值参数。不要捕获前一次构建的组件引用。

下面沿用第 1 节的模型。`x` 是逐点设计变量，`gamma_max` 是给定的惩罚上限，`objective` 是依赖至少一个工况位移的标量目标。示例中的 `apply_design` 每次从传入的 Assembly 重新定位工作本体。

```cpp
const auto apply_design = [gamma_max](Assembly &p_assembly, const torch::Tensor &p_x)
{
    auto &block = dynamic_cast<Element3D &>(p_assembly.get_part("gripper").get_element("body"));
    auto &model = dynamic_cast<TopologyModel &>(block.get_extension());
    auto &field = model.get_material_field("matrix");
    auto parameters = field.get_parameters();
    parameters.m_density = torch::sigmoid(p_x);
    field.set_parameters(parameters);

    const auto t = torch::clamp((-3. - p_x) / 3., 0., 1.);
    const auto penalty = gamma_max * t.pow(3) * (6. * t.square() - 15. * t + 10.);
    model.get_void_penalty().set_parameters(FSkewPenaltyParameters(penalty));
};

auto &assembly = controller.build_assembly();
apply_design(assembly, x);
const auto results = controller.get_solver().solve(assembly);

// Check convergence and the target load factor for all selected steps first.
const auto gradient = controller.get_sensitivity_analyzer().get_sensitivity(
    {"grip_left", "grip_right"}, x, apply_design, objective);
```

- `controller.get_solver().solve` 在数值阶段关闭梯度。灵敏度阶段从新的设计叶张量出发，允许 `clone`、设备复制、分区选择、广播、插值和积分追踪梯度。禁止在新 Runtime 中分离输入或复用数值求解缓存。
- 若目标还依赖载荷 Jacobian，沿用 `get_jacobian_sensitivity`，确保附加切线也连接到设计变量。初始 GC 仍按根工况指定，子工况延续父解。所有工况共用同一份材料分布和惩罚设置。
- 只求体积分数梯度时，直接在启用自动微分的上下文中 `build_assembly → apply_design → assembly.build_runtimes → get_volume_fraction`，通过 LibTorch 对设计张量求导。无需构造依赖 GC 的虚假目标。

## 9. 实施顺序与验收

| 阶段 | 交付 | 通过条件 |
| --- | --- | --- |
| 1 | 通用扩展协议和编译边界 | 模组开关 ON/OFF、C API 开关 ON/OFF 均能构建。关闭模组运行原有测试，开启后无扩展模型结果一致。检查共享库仍只导出原有公共接口 |
| 2 | `test_material_field.cpp` | 单一高斯点扰动、全密度、常数半密度、RAMP/SIMP、重叠及非连续分区。检查能量、应力、内力和切线，未选择的材料保持原值。校验非法输入、升阶和导出保护 |
| 3 | `test_solid_hessian.cpp` | 六种单元检查 $H_a=H_a^T$、$\sum_a H_a=0$、$\sum_a X_{ai}H_a=0$。用物理坐标中心差分验证畸变 C3D8 和曲边 C3D10，模组关闭时也运行 |
| 4 | `test_fskew.cpp` | C3D4 贡献为零。对非仿射位移验证 C3D10 等单元有非零贡献。仿射位移惩罚为零。对照能量的一、二阶自动微分及方向差分，检查切线对称、重复节点归并和实例旋转 |
| 5 | `test_topology_sensitivity.cpp` 与 `topology_test.cpp` | 材料、惩罚分别和联合启用，比较收敛结果的伴随梯度与重新求解的中心差分。覆盖多根工况、同一 Part 多实例、重复重建、CPU 和可用的 CUDA 设备 |

对端到端梯度，选取内部设计点与单位方向 $d$，比较 $\nabla J\cdot d$ 和 $[J(x+hd)-J(x-hd)]/(2h)$。两侧各自重建并收敛至相同目标载荷，扫描多个步长，避免把求解误差、接触状态切换或裁剪拐点误判为导数错误。

### 公式校核记录

设计阶段使用独立的 float64 张量计算检查了一个畸变 C3D8 的单个积分点。令节点为立方体八角加随机扰动，积分位置取自然坐标 $(0.31,-0.47,0.23)$。沿物理坐标各轴偏移 $10^{-5}$，通过 Newton 逆映射得到自然坐标，再对物理形函数梯度作中心差分。Hessian 最大绝对误差约为 $8.3\times10^{-12}$。对同一点随机位移的惩罚能直接自动微分，内力与切线的最大绝对误差分别约为 $1.3\times10^{-15}$ 和 $3.3\times10^{-16}$。

上述记录仅校核公式。实际 C++ 组件、装配、跨平台构建和端到端灵敏度仍须按表验证。
