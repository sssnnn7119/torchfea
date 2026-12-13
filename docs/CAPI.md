# TorchFEA C 接口

[公开头文件](../include/torchfea.h) 可在 C99 或 C++ 项目中独立包含。[纯 C 压力示例](../example/c/pressure_test.c) 使用与原生 C++ 示例相同的 C3D4 网格、求解设置和目标函数。数值比对、异常输入和生命周期测试见 [C99 集成测试](../tests/c/test_capi.c)。

## 构建与安装

先按 [README](../README.md#build) 配置 LibTorch。在 TorchFEA 源码根目录执行以下命令。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_CAPI=ON
cmake --build build/native --config Release --target torchfea_capi pressure_test_c test_capi --parallel 4
ctest --test-dir build/native -C Release -R '^capi' --output-on-failure
cmake --install build/native --config Release --prefix /path/to/sdk
```

在仓库根目录运行示例。默认输入为 `example/models/pressure_c3d4.inp`，输出目录为 `build/example/output/pressure_test`。四个工作线程默认使用两个 CPU 和两个 CUDA 工作槽。四条路线分别从零载荷加载到 0.04 kPa，再继续到 0.06 kPa。第三个参数指定后两个工作线程的设备，以下命令让四个线程全部使用 CPU。

```sh
build/native/pressure_test_c example/models/pressure_c3d4.inp build/c3d4-c cpu
```

示例将压力设为 0.06，求解容差设为 1e-8，输出模型、单步结果、日志、节点位移和参考点绕 Y 轴转角对原始节点坐标的梯度。输出文件名与 C++ 版一致，对照运行时请使用不同目录。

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

| 用途 | 格式 | 示例 |
| --- | --- | --- |
| 创建 | `torchfea_create_类名` | `torchfea_create_WorkCondition` |
| 销毁 | `torchfea_destroy_类名` | `torchfea_destroy_WorkCondition` |
| 方法 | `torchfea_function_类名_方法名` | `torchfea_function_FEAController_solve` |

类名沿用内核拼写，保留 `FEAController` 等缩写。方法名使用小写下划线。静态方法同样使用 `function`，例如 `torchfea_function_FeaInp_from_inp`。C 结构体和句柄类型使用小写下划线。

下面的 C 函数读取包含求解设置和工况树的模型，求解后取回指定工况的独立结果。

```c
#include "torchfea.h"

torchfea_status solve_model(const char *p_path, const char *p_step,
                            torchfea_handle_static_result **p_out)
{
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    *p_out = NULL;
    torchfea_status status = torchfea_function_FEAController_load_model(p_path, NULL, 0, &controller);
    if (status == TORCHFEA_OK)
        status = torchfea_function_FEAController_solve(controller, NULL);
    if (status == TORCHFEA_OK)
        status = torchfea_function_FEAController_get_solver(controller, &solver);
    if (status == TORCHFEA_OK)
        status = torchfea_function_StaticImplicitSolver_get_result(solver, p_step, p_out);
    torchfea_destroy_FEAController(controller);
    return status;
}
```

调用者提供有效的输出槽。成功后调用 `torchfea_function_StaticResult_get_info` 检查 `m_converged`、`m_factor` 和 `m_has_gc`。未收敛或被跳过的步骤也有结果记录。使用完毕调用 `torchfea_destroy_StaticResult`。若状态码非零，在当前线程下一次返回状态码的调用前读取 `torchfea_function_Error_get_last_error()`。

## 直接建模

[直接建模测试](../tests/c/test_capi.c) 中的 `test_definition_tree` 从坐标数组建立完整模型，并与 INP 导入的结果进行对照。

1. 通过 `torchfea_create_Tensor` 输入双精度坐标与材料参数。使用零起始节点连接表、索引总数和可选初始材料创建单元块。传入 `NULL` 可稍后通过 `torchfea_function_ElementDefinition_add_material` 添加材料。在将块交给 Part 前完成分配，`p_restricted` 非零时仅作用于指定的块内行号。
2. 在 PartDefinition 上设置单元块和节点集。使用 `torchfea_create_SurfaceDefinition` 创建曲面，通过 `torchfea_function_SurfaceDefinition_add_group` 添加单元块名、块内行号列表和面号，再通过 `torchfea_function_PartDefinition_set_surface` 登记曲面。行号和面号从零开始，S1 对应 0。升阶会在 Runtime 中为线性单元生成中点。
3. 创建 AssemblyDefinition，按名称设置 Part、Instance、ReferencePoint、Couple、两种边界和所需的载荷定义。设置 Part 时保存当前快照，后续修改源 PartDefinition 后需重新设置。其余只读子定义通过共享指针保留。
4. 用 `torchfea_create_FEAController` 创建控制器，再添加工况。编辑已有模型时，先对控制器借出的定义调用 `AssemblyDefinition_clone`，可用 `AssemblyDefinition_get_part` 取得可编辑的 Part 副本。新控制器不继承旧控制器的工况树。

## 拓扑建模

`torchfea_create_WeightedMaterialDefinition` 接收已有材料定义及最终权重，返回普通材料定义句柄，可沿用 `torchfea_function_ElementDefinition_add_material` 的分区方式。原材料、外层材料和独立能量定义各自持有引用，调用方应分别释放所拥有的句柄。

用 `torchfea_create_FSkewPenaltyDefinition` 创建惩罚定义，在单元块加入 Part 之前调用 `torchfea_function_Element3DDefinition_add_energy`。查询得到的能量定义用 `torchfea_destroy_ElementEnergyDefinition` 释放。本体和运行时的 `get_energy` 返回借用视图。局部位移形状为 `[E,A,3]`，单独计算能量项的切线返回 `[E,A,A,3,3]`，各轴依次为单元、行节点、列节点、行分量和列分量。示例见 [C99 测试](../modules/topology/tests/test_topology_capi.c)。

## 面拓扑与三角网格

以下省略 `torchfea_function_` 前缀。`Element3D_get_surface_count` 和 `Element3D_get_surface_nodes` 按零起始面号读取单元局部节点。可用 `Part_get_surface` 查询自动生成的 `part_extern` 或普通命名曲面。`Surface_get_definition` 返回分组定义。`Surface_get_triangle_mesh` 返回 CPU 上的零件节点索引，`SurfaceRuntime_get_triangle_mesh` 返回运行设备上的同一连接表。两者都是 int64 张量，形状为 `[三角形数, 3]`。升阶后用 `PartRuntime_get_nodes` 配套读取完整坐标。

## 从 INP 导入单个零件

调用 `torchfea_function_FeaInp_to_part(inp, "final_model", &part)` 可获得独立的 `torchfea_handle_part_definition *`，此后可立即释放 INP 文档。将零件交给 `torchfea_function_AssemblyDefinition_set_part` 后，用 `torchfea_destroy_PartDefinition(part)` 释放调用方的句柄。未找到名称时返回 `TORCHFEA_OUT_OF_RANGE`，输出句柄为 NULL。完整的装配过程见 [C99 示例](../example/c/pressure_test.c)。

## 从 INP 配置求解

1. 调用 `FeaInp_from_inp` 和 `FeaInp_to_controller` 导入支持的模型定义。工况和求解选项由调用者提供，详见 [INP 转换](INP.md)。下文方法名省略 `torchfea_function_`。
2. 按需用 `StaticOptions_get_defaults` 初始化选项，填写 `m_worker_devices` 与 `m_worker_count`，再调用 `FEAController_set_solver`。默认使用单个 CPU 工作线程，CUDA 设备名可填写 `cuda:0`。替换求解器会清空原有步骤。
3. 通过 `FEAController_get_definition` 和 `AssemblyDefinition_get_load_name` 查出载荷名。每个 WorkCondition 为所有载荷指定目标参数。通过 `StaticImplicitSolver_add_step` 注册工况，父工况传 NULL 时创建独立根工况。要接续之前的步骤，显式传入其名称。
4. 调用 `FEAController_solve`。初值可用已保存结果的 GC，传 NULL 使用默认初值。也可以调用 `FEAController_solve_with_initial_gc` 或 `StaticImplicitSolver_solve_with_initial_gc`，传入对应的根工况名数组、借用的 float64 向量句柄数组及条目数。省略的根使用零初值，子工况沿用父工况收敛解。重复、未知或非根名称会返回错误。求解后用 `StaticImplicitSolver_get_result` 按名称取回结果。
5. 在指定工况下求力或势能时，通过 `StaticResult_get_work_condition` 取回目标载荷，用 `AssemblyRuntime_apply` 显式施加对应的父工况、目标工况和已接受比例。根步骤的父工况为 NULL。再以结果的 GC 调用装配接口。GC 本身不包含载荷状态。

## 运行时与稀疏方程

`FEAController_solve` 每次从定义树重新构建本体。需要对已修改的工作参数直接求解时，先调用 `FEAController_build_assembly`，通过 Assembly 获取 Part、Instance、ReferencePoint 或材料并设置参数，随后调用 `StaticImplicitSolver_solve`。只需要装配时可直接调用 `Assembly_build_runtimes` 和 `AssemblyRuntime_apply`。查询未构建的 Runtime 会返回错误。

`AssemblyRuntime_get_free_rgc_indices` 返回 GC 各行对应的 RGC 索引。`Element3D_get_gaussian_points` 在构建运行时之前按当前参数查询零件局部高斯点。运行时通过 `Element3DRuntime_get_gaussian_points`、`get_shape_functions`、`get_shape_hessians`、`get_weights` 读取积分信息。`Element3DRuntime_get_deformation_gradient`、`get_first_piola_stress` 和 `get_strain_energy_density` 接收同设备上的零件局部节点位移。返回的张量句柄由调用方释放。

`AssemblyRuntime_assemble_gc_system` 和 `AssemblyRuntime_assemble_rgc_system` 都接收 GC。前者返回独立坐标下的残量与切线，后者返回完整坐标下的力与切线。`System_get_indices` 返回形状为 `[2,nnz]` 的 int64 索引，`System_get_values` 返回 `[nnz]` 系数。二者可交给 `SparseSolver_from_coo`，随后可调用 `factorize` 和 `solve`。需要把索引复制到调用侧时使用 `Tensor_copy_indices_to_cpu`。

## 句柄生命周期

- 头文件标注 Owned 的句柄由调用者销毁一次，销毁函数接受 NULL。11 种载荷参数共用 `torchfea_destroy_LoadParameters`。工况持有参数引用，求解器注册工况后可以释放调用侧的临时句柄。
- 借用视图无需释放。Controller 销毁后，其所有视图失效。替换 Solver 后重新获取 Solver。调用 `build_assembly`、`initialize` 或 `solve` 后重新获取 Assembly、Part 和 Runtime。重新构建 Runtime 后旧 Runtime 失效。请串行操作同一 Controller。
- 结果、返回的 Tensor 和从结果取出的工况有独立生命周期。结构体中的字符串和形状指针仅在其所属对象有效期间可读。空输出槽用于接收新句柄，调用前先释放槽里已有的对象。

## 计算图与灵敏度

在已收敛且 Runtime 未重建的模型上从 Controller 取得 StaticSensitivityAnalyzer。可查询单步载荷 Jacobian，也可指定多个工况求普通灵敏度或 Jacobian 灵敏度。

- `apply_design` 接收独立 Assembly 和开启梯度的设计变量。可通过 `Assembly_get_part` 与 `Part_set_parameters` 将坐标写入工作模型。Controller 每次求解都会根据定义重新创建 Assembly，临时参数不会写回模型定义。
- `objective` 按请求顺序接收各工况的状态，可使用 GC、Runtime 和所选载荷 Jacobian。返回一个新建的标量 Tensor 句柄，内核接管该句柄。回调期间借用的输入不可释放或留待以后访问。回调失败应返回非零状态码。
- `Tensor_select`、`Tensor_add`、`Tensor_mul`、`Tensor_square` 和 `Tensor_sum` 保留计算图。通过 CPU 数组复制数值后再创建 Tensor 会切断原图。

### 与 LibTorch 共享计算图

`Tensor_from_aten` 成功时接管一个独立分配的 `at::Tensor*`，失败时所有权仍属于调用方。`Tensor_to_aten` 返回一个新的 `at::Tensor*`，与原 Tensor 共享存储和计算图。调用方要么把它移交给对应的 LibTorch 接收函数，要么调用 `torchfea_destroy_AtenTensor` 一次。禁止传入数据地址、Python 对象地址、栈对象地址或已经移交的指针。双方必须使用同一份 LibTorch 和兼容的 C++ 运行库。

[Python 往返测试](../tests/python/test_capi_graph.py) 使用 PyTorch 的内部 `torch._C._aoti` 接口，在 Python 中构造 `3*x`，在 C 中求平方，再回到 Python 反向传播验证梯度。该接口随 PyTorch 版本变化，测试在缺少相应方法时跳过。独立 LibTorch SDK 和普通 C 调用均不需要 Python。

Linux 下若 Conda 预先加载了较旧的 `libstdc++.so.6`，可能出现 `GLIBCXX` 符号版本错误。可在进程启动后先加载 TorchFEA 动态库，再导入 PyTorch，或使用与编译器匹配的 C++ 运行库。
