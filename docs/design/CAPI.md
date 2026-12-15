# TorchFEA C 接口

[公开头文件](../../include/torchfea.h) 可在 C99 或 C++ 项目中独立包含。[纯 C 压力示例](../../example/c/pressure_test.c) 使用与原生 C++ 示例相同的 C3D4 网格、求解设置和目标函数。数值比对、异常输入和生命周期测试见 [C99 集成测试](../../tests/c/test_capi.c)。

## 接口分工

[`src/api`](../../src/api) 按职责实现同一套 C 接口。所有模块共用 [`common.h`](../../src/api/common.h) 中的句柄、参数转换和异常处理。Python 的 [签名生成器](../../python/generate_signatures.py) 直接读取 `include/torchfea.h`。

| 源文件                          | 职责                                             |
| ------------------------------- | ------------------------------------------------ |
| `common.cpp`、`tensor.cpp`      | 线程错误信息、日志、张量与 ATen 句柄             |
| `inp.cpp`、`controller.cpp`     | INP 读写、旧模型转换、模型存取、初始化与求解入口 |
| `part.cpp`、`elements.cpp`      | 零件、曲面、单元定义、积分点与力学量             |
| `materials.cpp`、`topology.cpp` | 材料定义、本构计算、加权材料与附加能量           |
| `assembly.cpp`、`loads.cpp`     | 装配、约束、边界、载荷、自由度与方程组           |
| `solver.cpp`                    | 求解选项、工况树、静力结果与稀疏线性求解器       |
| `sensitivity.cpp`               | 设计与目标回调、工况状态、Jacobian 和灵敏度      |

## 构建与安装

先按 [README](../../README.md#build-from-source) 配置 LibTorch。在 TorchFEA 源码根目录执行以下命令。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_CAPI=ON
cmake --build build/native --config Release --target torchfea_capi pressure_test_c test_capi --parallel 4
ctest --test-dir build/native -C Release -R '^capi' --output-on-failure
cmake --install build/native --config Release --prefix /path/to/sdk
```

在仓库根目录运行示例。默认输入为 `example/models/pressure_c3d4.inp`，输出目录为 `build/example/output/pressure_test`。默认配置两个 CPU 工作线程和两个 CUDA 工作线程。四条独立路径分别从零载荷加载至 0.04 kPa，再继续加载至 0.06 kPa。第三个参数指定后两个工作线程的设备，以下命令让四个线程全部使用 CPU。

```sh
build/native/pressure_test_c example/models/pressure_c3d4.inp build/c3d4-c cpu
```

静力求解容差为 `1e-8`。第一条路径的预压和末步平衡解分别保存为 `pressure_preload.tres` 和 `pressure.tres`，末步节点位移保存为 `pressure_displacements.csv`。C 与 C++ 示例采用相同的输出文件名，数值对照时应分别指定输出目录。

两个工况共同定义参考点 `RP1` 绕 Y 轴的平衡转角增量 `J = Ry(0.06 kPa) − Ry(0.04 kPa)`。设计向量按初始节点坐标、初始剪切模量 `mu`、体积模量 `kappa` 的顺序排列。材料参数来自 `C3D4` 单元块的 `NeoHookean` 材料 `material_0`。一次灵敏度调用计算 `J` 对全部设计变量的梯度，节点坐标梯度和材料参数导数分别写入 `pressure_sensitivity.csv` 和 `pressure_material_sensitivity.csv`。各列定义见[两工况灵敏度分析](../guide/sensitivity.md#两工况转角增量对节点坐标和材料参数的导数)。

外部项目的 `CMakeLists.txt` 仅需声明 C 编译器及已安装的库。

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyAnalysis LANGUAGES C)
find_package(TorchFEA CONFIG REQUIRED)
add_executable(my_analysis main.c)
target_link_libraries(my_analysis PRIVATE TorchFEA::capi)
```

配置外部项目时指定 `-DCMAKE_PREFIX_PATH=/path/to/sdk`。调用者修改自己的源文件后，只需重新构建自己的目标。SDK 安装头文件、动态库和 CMake 配置。LibTorch 由运行环境提供，需与构建版本匹配。Linux 上若使用 Python 环境的 PyTorch，可在构建及运行外部项目之前设置库搜索路径。

```sh
export LD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Windows 需将 TorchFEA 与 LibTorch 的 DLL 目录加入 `PATH`。macOS 需让动态加载器能解析相应的 dylib。

## 命名与调用

| 用途 | 格式                            | 示例                                    |
| ---- | ------------------------------- | --------------------------------------- |
| 创建 | `torchfea_create_类名`          | `torchfea_create_WorkCondition`         |
| 销毁 | `torchfea_destroy_类名`         | `torchfea_destroy_WorkCondition`        |
| 方法 | `torchfea_function_类名_方法名` | `torchfea_function_FEAController_solve` |

类名沿用内核拼写，保留 `FEAController` 等缩写。方法名使用小写下划线。静态方法同样使用 `function`，例如 `torchfea_function_FeaInp_from_inp`。C 结构体和句柄类型使用小写下划线。

下面的 C 函数从同一份模型存档读取装配定义和工况树，求解后取回指定工况的独立结果。

```c
#include "torchfea.h"

/* Solves a saved model and returns an owned result for the requested step. */
torchfea_status solve_model(const char *p_path, const char *p_step,
                            torchfea_handle_static_result **p_out)
{
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    *p_out = NULL;
    torchfea_status status = torchfea_function_FEAController_load_model(p_path, NULL, 0, &controller);
    if (status == TORCHFEA_OK)
        status = torchfea_function_FEAController_solve(controller);
    if (status == TORCHFEA_OK)
        status = torchfea_function_FEAController_get_solver(controller, &solver);
    if (status == TORCHFEA_OK)
        status = torchfea_function_StaticImplicitSolver_get_result(solver, p_step, p_out);
    torchfea_destroy_FEAController(controller);
    return status;
}
```

调用者提供有效的输出槽。成功后调用 `torchfea_function_StaticResult_get_info` 检查 `m_converged`。收敛工况可读取位移、保存 `.tres` 并参与后处理。未收敛或跳过的工况仅保留状态，`m_has_gc` 为零，`StaticResult_save` 直接返回。使用完毕调用 `torchfea_destroy_StaticResult`。若状态码非零，在当前线程下一次返回状态码的调用前读取 `torchfea_function_Error_get_last_error()`。

## 直接建模

[直接建模测试](../../tests/c/test_capi.c) 中的 `test_definition_tree` 从坐标数组建立完整模型，并与 INP 导入的结果进行对照。

1. 通过 `torchfea_create_Tensor` 输入双精度坐标与材料参数。使用零起始节点连接表、索引总数和可选初始材料创建单元块。传入 `NULL` 可稍后通过 `torchfea_function_ElementDefinition_add_material` 添加材料。在将块交给 Part 前完成分配，`p_restricted` 非零时仅作用于指定的块内行号。
2. 在 PartDefinition 上设置单元块和节点集。使用 `torchfea_create_SurfaceDefinition` 创建曲面，通过 `torchfea_function_SurfaceDefinition_add_group` 添加单元块名、块内行号列表和面号，再通过 `torchfea_function_PartDefinition_set_surface` 登记曲面。行号和面号从零开始，S1 对应 0。通过 `torchfea_function_PartDefinition_set_order` 启用二次升阶后，Part 在初始化时为每条共享边分配一个中间节点编号。
3. 创建 AssemblyDefinition，按名称设置 Part、Instance、ReferencePoint、Couple、两种边界和所需的载荷定义。设置 Part 时保存当前快照，后续修改源 PartDefinition 后需重新设置。其余只读子定义通过共享指针保留。
4. 用 `torchfea_create_FEAController` 创建控制器，再添加工况。编辑已有模型时，先对控制器借出的定义调用 `AssemblyDefinition_clone`。修改源节点可直接调用 `AssemblyDefinition_set_part_parameters`。修改网格拓扑时，用 `AssemblyDefinition_get_part` 取得零件定义副本，编辑后用 `AssemblyDefinition_set_part` 写回。用更新后的定义创建新控制器并注册工况树。

## 拓扑建模

`torchfea_create_WeightedMaterialDefinition` 接收已有材料定义及最终权重，返回普通材料定义句柄，可沿用 `torchfea_function_ElementDefinition_add_material` 的分区方式。原材料、外层材料和独立能量定义各自持有引用，调用方应分别释放所拥有的句柄。

用 `torchfea_create_FSkewPenaltyDefinition` 创建惩罚定义，在单元块加入 Part 之前调用 `torchfea_function_Element3DDefinition_add_energy`。查询得到的能量定义用 `torchfea_destroy_ElementEnergyDefinition` 释放。`torchfea_function_Element3D_get_energy` 返回借用的能量项视图。局部位移形状为 `[E,A,3]`，单独计算能量项的切线返回 `[E,A,A,3,3]`，各轴依次为单元、行节点、列节点、行分量和列分量。示例见 [C99 测试](../../modules/topology/tests/test_topology_capi.c)。

## 面拓扑与三角网格

以下省略 `torchfea_function_` 前缀。初始化后，用 `Element3D_get_surface_count` 和 `Element3D_get_surface_nodes` 按零起始面号读取单元局部节点。用 `Part_get_surface` 查询自动生成的 `part_extern` 或普通命名曲面，`Surface_get_definition` 返回分组定义。

`Surface_get_triangle_mesh` 返回形状为 `[三角形数, 3]` 的 int64 零件节点索引。对应的坐标由 `Part_get_reference_nodes` 提供，包含升阶生成的中间节点。`Part_get_nodes` 只返回原始节点坐标。需要装配坐标时，使用 `Instance_get_nodes` 读取放置后的全部节点。

调用 `Assembly_prepare` 后，可用 `Surface_get_group_count` 遍历插值分组，再按组索引调用 `Surface_get_connectivity`、`Surface_get_points` 和 `Surface_get_normals` 读取连接关系、积分点和法向量。

## 转换旧模型

`torchfea_function_Compat_load_legacy_model` 直接把旧版 NPZ 模型读入新控制器。调用 `FEAController_save_model` 一并保存装配定义和求解器工况树，用完释放控制器。可选模块的开关和示例见[兼容模块说明](../../modules/compat/README.md)。

## 从 INP 导入单个零件

调用 `torchfea_function_FeaInp_to_part(inp, "final_model", &part)` 可获得独立的 `torchfea_handle_part_definition *`，此后可立即释放 INP 文档。将零件交给 `torchfea_function_AssemblyDefinition_set_part` 后，用 `torchfea_destroy_PartDefinition(part)` 释放调用方的句柄。未找到名称时返回 `TORCHFEA_OUT_OF_RANGE`，输出句柄为 NULL。完整的装配过程见 [C99 示例](../../example/c/pressure_test.c)。

## 从 INP 配置求解

1. 调用 `FeaInp_from_inp` 和 `FeaInp_to_controller` 导入支持的模型定义。工况和求解选项由调用者提供，详见 [INP 转换](INP.md)。下文方法名省略 `torchfea_function_`。
2. 按需用 `StaticOptions_get_defaults` 初始化选项，填写 `m_worker_devices` 与 `m_worker_count`，再调用 `FEAController_set_solver`。默认使用单个 CPU 工作线程，CUDA 设备名可填写 `cuda:0`。替换求解器会清空原有工况树和根工况初值。
3. 通过 `FEAController_get_definition` 和 `AssemblyDefinition_get_load_name` 查出载荷名。每个 WorkCondition 为所有载荷指定目标参数。通过 `StaticImplicitSolver_add_step` 注册工况，父工况传 NULL 时创建独立根工况。要接续之前的步骤，显式传入其名称。
4. 使用 `FEAController_get_solver` 取得求解器借用句柄。按需调用 `StaticImplicitSolver_set_initial_guess(solver, names, values, count)` 设置根工况初值。省略的根工况从零位移开始，子工况继承父工况的平衡解。
5. 调用 `FEAController_solve(controller)` 求解。通过 `StaticImplicitSolver_get_result` 按名称取得工况结果。
6. 求解结束后，工作线程的装配副本随求解退出而释放。通过 `FEAController_get_assembly` 取得控制器保留的 CPU 模型。对收敛工况，用 `StaticResult_get_gc` 读取结果位移，传给 `Assembly_gc_to_rgc` 展开为完整位移。

`torchfea_function_StaticImplicitSolver_set_initial_guess` 的 `values` 是借用的张量句柄数组。每个张量为有限的一维 `float64` 向量，长度等于独立自由度数，元素按 GC 编号排列。

| 调用参数               | 作用                                                            |
| ---------------------- | --------------------------------------------------------------- |
| `names, values, count` | 按数组下标将 `count` 个初值与已登记的根工况一一对应。名称须唯一 |
| `NULL, NULL, 0`        | 清空根工况初值                                                  |

求解器在设置时保存独立的 CPU 数值副本。每次设置整体替换原配置，后续调用 `torchfea_function_FEAController_solve(controller)` 时复用当前配置。初值只保存在求解器内存中，模型存档与模型哈希均不包含初值。

## 模型初始化与后处理

`FEAController_initialize` 从定义快照创建 CPU 模型并完成自由度编号。组件的模型参数只读。装配通过 `prepare` 准备计算数据，通过 `apply` 切换工况。静力求解统一从控制器发起，首次求解时自动初始化，后续求解复用已构建的模型。求解器负责管理工况树、根工况初值和结果。

### 按工况计算力和能量

1. 调用 `Assembly_prepare(assembly)`，根据当前参数准备几何、积分和装配数据。重新准备会清除该模型当前施加的工况。只切换载荷时可以复用这些数据。
2. 用 `StaticResult_get_info` 确认 `m_converged` 非零，调用 `StaticResult_get_work_condition(result, &step)` 取回与位移配对的工况。
3. 调用 `Assembly_apply(assembly, NULL, step, 1.)` 施加载荷。使用后调用 `torchfea_destroy_WorkCondition` 释放工况。

`Assembly_is_prepared` 返回当前准备状态。`BaseLoad_has_parameters` 用于确认载荷已绑定工况。`StaticImplicitSolver_get_linear_solver_backend` 按注册顺序从后向前查找首个执行过线性求解的工况，并返回其后端名称。初始值为 `not_run`。

`Instance` 和 `BaseLoad` 的 `get_potential_energy`、`get_force`、`get_force_and_tangent` 接收完整 RGC。调用 `Instance_get_local_displacement` 可得到 `Element3D` 同名接口需要的零件局部位移。力的两个输出为展平索引和对应的分量值，切线的两个输出为 COO 索引和系数。每个输出槽使用独立变量，用完分别销毁 Tensor 句柄。

### 查询编号与材料

通过 `Assembly_get_num_gc_dofs`、`Assembly_get_num_rgc_dofs`、`Assembly_get_initial_gc` 和 `Assembly_get_rgc_slice` 查询自由度数量、零初值及坐标区间。`Assembly_get_free_rgc_indices` 返回 GC 各行对应的 RGC 索引。这些查询在初始化后即可使用。

八种内置本构材料通过一次 `<材料名>_get_parameters` 调用读取模型参数，输出顺序见公开头文件。例如 `torchfea_function_NeoHookean_get_parameters(law, &mu, &kappa)` 返回两个独立的 CPU Tensor 句柄。每个输出使用独立的指针变量，用完分别调用 `torchfea_destroy_Tensor`。按字段查询时，`NeoHookeanDefinition_get_mu` 返回定义中的初始值，`NeoHookean_get_mu` 返回最近一次准备的计算值。

用 `Assembly_get_load_rgc_slice`、`Assembly_get_constraint_rgc_slice` 和 `Assembly_get_boundary_rgc_slice` 查询各类组件自身的区间。用 `Assembly_get_constraint_input_dofs`、`Assembly_get_constraint_output_dofs` 和 `Assembly_get_boundary_output_dofs` 查询驱动、从属和固定分量的 RGC 编号。

`Element3D_get_local_rgc_indices` 返回 Part 局部编号。`Instance_get_element_rgc_indices` 和 `Instance_get_element_gc_indices` 按单元块名称返回装配编号。三个接口均返回独立的 CPU int64 Tensor，形状为 `[单元, 节点, 3]`。缺少直接 GC 编号的分量用 `-1` 表示。

`Part_get_node_set` 和 `Part_get_surface_connectivity` 返回升阶后的局部编号。混合曲面以偏移量和展平节点编号表示，第 `i` 个面的节点区间为 `[offsets[i], offsets[i+1])`。`Instance_get_selected_nodes` 和 `Instance_get_node_rgc_indices` 按输入顺序返回实例坐标和对应的完整坐标索引。

### 积分点与稀疏方程

`Element3D_get_gaussian_points` 可在初始化后直接查询零件局部高斯点坐标。准备模型后，用 `Element3D_get_shape_functions`、`Element3D_get_shape_hessians` 和 `Element3D_get_weights` 读取积分数据。将形状为 `[节点数, 3]` 或展平的零件局部 float64 位移传给 `Element3D_get_deformation_gradient`、`Element3D_get_first_piola_stress` 和 `Element3D_get_strain_energy_density`，得到各积分点的变形梯度、第一类 Piola 应力和应变能密度。

`Element3D_get_nodal_volumes` 返回局部节点编号和体积权重。已有变形梯度时可直接用 `Element3D_get_first_piola_stress_from_gradient` 求应力。单一材料的能量密度、应力和可选切线分别由 `MaterialsBase_strain_energy_density_C3` 和 `MaterialsBase_material_Constitutive_C3` 提供。

`Assembly_assemble_gc_system` 和 `Assembly_assemble_rgc_system` 都接收 GC。前者返回独立坐标下的残量与切线，后者返回完整坐标下的力与切线。`System_get_indices` 返回形状为 `[2,nnz]` 的 int64 索引，`System_get_values` 返回 `[nnz]` 系数。二者可交给 `SparseSolver_from_coo`，随后调用 `SparseSolver_factorize` 和 `SparseSolver_solve`。需要把索引复制到调用侧时使用 `Tensor_copy_indices_to_cpu`。用完分别调用 `torchfea_destroy_System` 和 `torchfea_destroy_SparseSolver` 释放系统与求解器。

## 句柄生命周期

-   头文件标注 Owned 的句柄由调用者销毁一次，销毁函数接受 NULL。11 种载荷参数共用 `torchfea_destroy_LoadParameters`。通过 `WorkCondition_set_load_parameters` 按名称设置目标。施加工况后，`BaseLoad_get_parameter_values` 返回按 Jacobian 列顺序排列的当前值副本。工况持有参数引用，求解器注册工况后可以释放调用侧的临时句柄。
-   借用视图无需释放。Controller 销毁后，其所有视图失效。替换 Solver 后重新获取 Solver。再次调用 `FEAController_initialize` 会重建 Assembly 并清空求解器中的结果，届时重新获取 Assembly 及其所有子组件视图。请串行操作同一 Controller。
-   结果、返回的 Tensor 和从结果取出的工况有独立生命周期。结构体中的字符串和形状指针仅在其所属对象有效期间可读。空输出槽用于接收新句柄，调用前先释放槽里已有的对象。

## 计算图与灵敏度

用 `torchfea_create_StaticSensitivityAnalyzer(definition, &analyzer)` 创建独立分析器。依次调用 `StaticSensitivityAnalyzer_add_result(analyzer, result)` 加入求解或读档得到的收敛结果。分析器核对模型哈希并按工况名保存各步，调用方用 `torchfea_destroy_StaticSensitivityAnalyzer` 释放分析器。

`AssemblyDefinition_get_model_hash` 返回的字符串借用当前线程的缓冲区，保留至该线程下次查询定义哈希。`StaticResult_get_model_hash` 返回的字符串随结果句柄有效。

批量查询时，调用 `StaticSensitivityAnalyzer_get_jacobians` 传入工况名与载荷名数组。用 `Jacobian_get_block` 按两个名称取出独立的矩阵。调用 `torchfea_destroy_Jacobian` 释放批量结果后，已取出的 Tensor 仍然有效。单个工况和载荷也可直接用 `StaticSensitivityAnalyzer_get_jacobian`。

普通灵敏度和 Jacobian 灵敏度共用两个同步回调。借用的定义、装配及子组件视图仅在对应回调期间有效。

-   `apply_design` 借用可写的装配定义副本和可求导的设计张量。`AssemblyDefinition_set_part_parameters(definition, name, nodes)` 替换节点坐标，`AssemblyDefinition_assign` 可整体替换定义。回调返回后，分析器核对模型哈希，构建并准备一份 CPU 装配。
-   `objective` 按请求顺序接收各工况的状态。用 `StaticSensitivityState_get_gc` 和 `StaticSensitivityState_get_jacobian` 取得各工况独立的位移与载荷 Jacobian 张量。回调返回一个由内核接管的新标量 Tensor 句柄，失败时返回非零状态码。
-   `StaticSensitivityState_apply` 在共享装配上施加所选工况并返回只读句柄。先读取当前工况的载荷值，再切换工况。再次用前一个状态调用该接口即可恢复原工况。沿 `Assembly_get_part`、`Part_get_element`、`Element3D_get_material` 可逐层查询模型。
-   `Tensor_select`、`Tensor_add`、`Tensor_mul`、`Tensor_square` 和 `Tensor_sum` 保留计算图。通过 CPU 数组复制数值后再创建 Tensor 会切断原图。

### 与 LibTorch 共享计算图

`Tensor_from_aten` 成功时接管一个独立分配的 `at::Tensor*`，失败时所有权仍属于调用方。`Tensor_to_aten` 返回一个新的 `at::Tensor*`，与原 Tensor 共享存储和计算图。调用方要么把它移交给对应的 LibTorch 接收函数，要么调用 `torchfea_destroy_AtenTensor` 一次。禁止传入数据地址、Python 对象地址、栈对象地址或已经移交的指针。双方必须使用同一份 LibTorch 和兼容的 C++ 运行库。

[Python 往返测试](../../tests/python/test_capi_graph.py) 使用 PyTorch 的内部 `torch._C._aoti` 接口，在 Python 中构造 `3*x`，在 C 中求平方，再回到 Python 反向传播验证梯度。该接口随 PyTorch 版本变化，测试在缺少相应方法时跳过。独立 LibTorch SDK 和普通 C 调用均不需要 Python。

Linux 下若 Conda 预先加载了较旧的 `libstdc++.so.6`，可能出现 `GLIBCXX` 符号版本错误。可在进程启动后先加载 TorchFEA 动态库，再导入 PyTorch，或使用与编译器匹配的 C++ 运行库。
