# 模型存档、结果回放与 INP 转换

[说明书目录](../README.md) · [完整算例](workflow.md) · [控制器](controller.md) · [装配](assembly.md) · [载荷与工况](loads.md) · [类与方法](../reference/inp.md)

| 任务                   | 文件和入口                                                            | 读取内容                                            |
| ---------------------- | --------------------------------------------------------------------- | --------------------------------------------------- |
| 保存模型，选择设备     | `controller.save_model(path)` → `fe.load_model(path, devices=...)`    | `.tfea` 中的装配定义、求解选项和完整工况树          |
| 检查某一步的平衡解     | `result.save(path)` → `fe.StaticResult.load(path)`                    | `.tres` 中的目标载荷、平衡位移、后端和设备          |
| 交换 Abaqus 网格或作业 | `fe.FeaInp.from_inp(path)` 或 `fe.FeaInp.from_controller(controller)` | `FeaInp` 文档，可以写回文本、提取零件或转换成控制器 |
| 迁移重构前的模型       | `fe.compat.load_legacy_model(path)`                                   | 从旧 `.npz` 转换出的控制器及一个 `legacy` 根工况    |

## 平衡状态的加载与恢复

本算例在 CPU 上读取[完整算例](workflow.md)生成的模型文件和结果文件。`load_model()` 读取模型定义与求解器配置，`initialize()` 根据模型拓扑分配自由度，`StaticResult.load()` 读取收敛结果。核对模型哈希后，可恢复完整广义位移和载荷并计算平衡残差。

```python
from pathlib import Path

import torchfea as fe

folder = Path("build/example/manual")
controller = fe.load_model(folder / "tetra.tfea", devices="cpu")
result = fe.StaticResult.load(folder / "bend.tres")
assembly = controller.initialize()
assert result.model_hash == controller.definition.get_model_hash()
assert result.converged
assert result.gc.numel() == assembly.get_num_gc_dofs()
start, _ = assembly.get_rgc_slice("RP1")
ry = assembly.gc_to_rgc(result.gc)[start + 4]

assembly.prepare()
assembly.apply(None, result.work_condition)
residual = assembly.assemble_gc_force(result.gc)
print(result.name, ry.item(), residual.norm().item())
```

**模型与结果按 `model_hash` 配对。** [模型哈希](../../src/include/assembly/assembly.h) 对装配定义的序列化字节计算 64 位 FNV-1a，表示为 16 位十六进制字符串。节点、连接表、材料、实例放置、约束、边界和载荷定义共同确定模型身份。调整工况目标、根工况初值、求解选项或工作设备时，模型哈希保持相同。

`result.work_condition` 保存平衡位移 `result.gc` 对应的完整目标载荷。重放时直接施加该工况，父工况只在求解过程中提供加载起点。未收敛或跳过的工况仅报告状态，`result.save(path)` 直接返回，已有文件保持原样。

[灵敏度分析](sensitivity.md)可直接使用已加载的定义和收敛结果。复用存档位移时，先核对自由度编号，再调用 [`controller.solver.set_initial_guess({"preload": result.gc})`](solver.md#根工况初值与续算) 设置根工况初值，随后调用 `controller.solve()`。

```python
analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])
jacobian = analyzer.get_jacobian("bend", "pressure")["bend"]["pressure"]
```

## 模型与求解器

`load_model()` 从同一个 `.tfea` 文件恢复两个对象。

-   [`AssemblyDefinition`](../../src/kernel/assembly/assembly.cpp) 记录装配结构和全部子定义。以压力为例，`PressureDefinition` 指定受力的实例和曲面。
-   [`StaticImplicitSolver`](../../src/kernel/solver/static/solver.cpp) 记录求解选项、工况顺序和父子关系。每个工况按载荷名称保存一整套 `LoadParameters`。例如 `preload` 和 `bend` 分别保存各自的压力值，父工况提供续算的初始状态。

修改压力值后，模型文件中只有 `solver` 成员的内容发生变化。根工况初值只保存在求解器内存中。读取模型后，根工况默认从零位移开始，可通过 `controller.solver.set_initial_guess(guesses)` 按根工况名称重新配置。

```python
assert controller.solver.get_parent("bend") == "preload"
for name in controller.solver.get_step_names():
    step = controller.solver.get_step(name)
    print(name, step.load_parameters["pressure"].pressure.item())
```

## 当前参数与持久定义

[`FEAController::save_model()`](../../src/kernel/controller.cpp) 写入可编辑的装配定义。`initialize()` 对定义树做深拷贝，建立只读的组件和自由度编号。求解器通过 `assembly.get_definition().get_model_hash()` 记录本次求解使用的定义哈希。单元连接表保留升阶前的原始编号。

修改节点坐标、材料参数或实例放置后，重新调用 `initialize()`，再求解并保存同一版本的模型与结果。

```python
part = controller.definition.get_part("final_model")
nodes = part.parameters.nodes.clone()
nodes[1, 0] = 1.01
part.parameters = fe.PartParameters(nodes)
assembly = controller.initialize()
controller.solve()
bend = controller.solver.get_result("bend")
if bend.converged:
    assert bend.model_hash == controller.definition.get_model_hash()
    controller.save_model(folder / "current-design.tfea")
    bend.save(folder / "current-design-bend.tres")
```

`.tfea` 保存输入值，重新构造时由 `prepare()` 恢复计算缓存。求导时需要的计算图由 `apply_design` 重新建立。`FEAController::load_model(path, devices)` 默认沿用文件中的工作线程设备列表，显式指定设备时使用新列表。CPU 主机可以用 `devices="cpu"` 读取原来配置多个 GPU 的模型。

## 存档结构

两个 ZIP 容器共用 `format` 和 `model_hash`。前者标明用途和格式版本，后者关联模型与结果。成功写入时覆盖同路径的旧存档。

| 文件         | 格式标识                  | 其他成员                                                                                             |
| ------------ | ------------------------- | ---------------------------------------------------------------------------------------------------- |
| 模型 `.tfea` | `TorchFEA.Model.4`        | `definition` 保存完整的装配定义树，`solver` 保存求解选项、工况顺序、父工况名和每个工况的全部载荷参数 |
| 结果 `.tres` | `TorchFEA.StaticResult.2` | `work_condition` 保存完整目标，`gc` 保存平衡位移，`status` 保存线性求解后端和执行设备                |

[`StaticResult::load()`](../../src/kernel/solver/static/result.cpp) 读回的 GC 为一维 CPU 双精度张量，`converged=True`。`execution_device` 是当时执行该工况的设备记录。读回时使用存档中的格式标识、成员名和张量类型校验输入。

### 定义序列化

```mermaid
flowchart TB
    A["AssemblyDefinition::serialize"] --> B["PartDefinition::serialize"]
    B --> C["TaggedDefinition::serialize 写入 C3D4"]
    C --> D["Element3DDefinition::write_fields 写入单元字段"]
    D --> E[".tfea 中的 definition"]
    F["AssemblyDefinition::deserialize"] --> G["PartDefinition::deserialize"]
    G --> H["ElementDefinition::deserialize"]
    H --> I["从 ElementDefinition 注册表取得 C3D4 的读取函数"]
    E -->|读取类型名| I
    I --> J["read_fields 恢复单元字段"]
```

[控制器](../../src/kernel/controller.cpp) 直接调用 [`AssemblyDefinition::serialize()` 和 `deserialize()`](../../src/kernel/assembly/assembly.cpp) 读写定义树。父定义按名称遍历子定义。写入时调用 `child->serialize(out)`，读取时调用对应的 `Definition::deserialize(in)`。

-   **类型名**　各具体定义用 `m_type` 声明名称，在各自的源文件中向所属定义基类注册。`get_type()` 向存档和 [C 接口](../../src/api/) 提供同一类型名。
-   **单元块**　[`TaggedDefinition::serialize()`](../../src/include/component.h) 统一写入类型名，再调用 `write_fields()`。例如 `C3D4Definition` 继承 [`Element3DDefinition`](../../src/kernel/part/elements/dimension3/element_3d.cpp) 的连接表、材料、分区和附加能量读写方法。[`ElementDefinition::deserialize()`](../../src/kernel/part/elements/base.cpp) 查表后创建具体单元定义，调用 `read_fields()` 恢复字段。
-   **嵌套材料**　[加权材料](../../modules/topology/weighted_material.cpp) 先写入比例张量，再调用 `m_material_def->serialize(out)` 写入基础材料。读取时由 [`MaterialDefinition::deserialize()`](../../src/kernel/part/elements/materials/base.cpp) 恢复基础材料。`TORCHFEA_ENABLE_TOPOLOGY` 控制加权材料与 [FSkew 附加能量](../../modules/topology/fskew_penalty.cpp) 的编译。
-   **求解器**　[`StaticOptions`](../../src/kernel/solver/static/solver.cpp) 读写迭代设置、增量控制和工作设备。`StaticImplicitSolver` 按顺序记录工况与父工况名。
-   **工况**　[`WorkCondition`](../../src/kernel/assembly/work_condition.cpp) 读写名称和参数表。每个 [`LoadParameters`](../../src/kernel/assembly/loads/base.cpp) 记录类型名和一维 `m_values`，`check_values()` 校验张量类型、维度和长度。

[`archive::Writer`](../../src/include/serialization/archive.h) 持有编码后的字节串。`Reader` 通过 `string_view` 借用原始数据，调用方保留数据至读取结束。`named()` 读写具名集合，`tensor()` 保存浮点类型、形状及脱离计算图的连续 CPU 数据，缺省张量标记为 `None`。`finish()` 确认当前成员已读完。

定义类型匹配失败时，各级 `deserialize()` 和 `FEAController::load_model()` 返回空指针。[命令行](../../applications/torchfea/application.cpp) 以状态码 `2` 退出，[C 接口](../../include/torchfea.h) 返回 `TORCHFEA_IO_ERROR`。读取含拓扑定义的模型时，使用启用拓扑模块的构建。

### 扩展类型注册

每个可扩展的定义基类维护独立注册表。文件保存类型名，读取时按所属类别查表。内置类型和拓扑模块在各自的 `.cpp` 中注册。自定义类型在首次读档和启动工作线程前完成注册。

| 基类                                                                                     | 注册示例                                                           | 注册内容                                       |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------- |
| [`LoadDefinition`](../../src/include/assembly/loads/base.h)                              | `LoadDefinition::register_type<PressureDefinition>()`              | 定义读取函数和工况参数构造函数                 |
| [`ConstraintDefinition`](../../src/include/assembly/constraints/base.h)                  | `ConstraintDefinition::register_type<CoupleDefinition>()`          | 约束定义读取函数                               |
| [`BoundaryDefinition`](../../src/include/assembly/boundarys/base.h)                      | `BoundaryDefinition::register_type<BoundaryConditionDefinition>()` | 边界定义读取函数                               |
| [`ElementDefinition`](../../src/include/part/elements/base.h)                            | `ElementDefinition::register_type<C3D4Definition>()`               | 创建空单元块并读取连接表和子定义               |
| [`MaterialDefinition`](../../src/include/part/elements/materials/base.h)                 | `MaterialDefinition::register_type<NeoHookeanDefinition>()`        | 材料定义读取函数                               |
| [`ElementEnergyDefinition`](../../src/include/part/elements/dimension3/element_energy.h) | `ElementEnergyDefinition::register_type<FSkewPenaltyDefinition>()` | 附加能量定义读取函数                           |
| [`BaseSurfaceDefinition`](../../src/include/part/surface/base_surface.h)                 | `BaseSurfaceDefinition::register_type<T3Definition>(0)`            | 面类型名称、节点数、积分分组顺序及面组构造函数 |

以 [`WeightedMaterial`](../../modules/topology/weighted_material.cpp) 为例，具体类的实现文件在匿名命名空间写入注册语句。

```cpp
namespace
{
    const bool registered = MaterialDefinition::register_type<WeightedMaterialDefinition>();
}
```

注册成功返回 `true`。同一类别的重复名称返回 `false`，保留首次登记的读取函数。[自定义点弹簧算例](../../tests/cpp/test_component_parameters.cpp) 演示注册前后对同一份零件存档的读取。

## FeaInp 转换接口

[`torchfea::inp::FeaInp`](../../src/include/inp/inp.h) 持有一个按源文件顺序排列的文档。Python 中的 [`fe.FeaInp`](../../python/torchfea/inp.py) 通过句柄持有它。按目标选择下表中的路径。

| 入口                                       | 产生的对象与用途                                                                                                           |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `FeaInp.from_inp(path)`                    | 读取文件为记录树，保留原文及额外关键字，适合继续转换或原文写回                                                             |
| `deck.to_inp(path)`                        | 把现有文档写到目标路径。对保持原样的记录复用原文和换行，写入时会覆盖目标文件                                               |
| `deck.to_part(name)`                       | 按 `*Part` 精确名称取独立的 `PartDefinition`，保留网格、材料、节点集和零件内的单元面。实例放置和装配条件可由调用方重新定义 |
| `deck.to_controller(create_instance=True)` | 导入零件以及支持的装配条件。C++ 返回 `unique_ptr<FEAController>`。传 `False` 只登记零件                                    |
| `FeaInp.from_controller(controller, ...)`  | 按模型的参考构型和已注册的顺序工况生成新的 Abaqus 作业文档，再用 `to_inp()` 写文件                                         |

`fe.from_inp(path_or_deck, create_instance=True)` 是 Python 的便捷入口，会直接返回控制器。`fe.FeaInp.from_inp(path)` 返回文档，适合只提取一个零件或保留原文及额外关键字。

### 导出与重新导入

本例将已加载的控制器导出为顺序加载作业，再分别读取零件和完整模型。导入的控制器使用默认静力求解器。调用方按载荷名称设置目标参数并注册工况。

```python
job = fe.FeaInp.from_controller(controller, nlgeom=True, initial_increment=0.1)
job.to_inp(folder / "tetra.inp")

deck = fe.FeaInp.from_inp(folder / "tetra.inp")
part = deck.to_part("final_model")
assert part.parameters.nodes.shape == (4, 3)

imported = deck.to_controller()
assert imported.solver.get_step_names() == []
assert imported.initialize().get_num_gc_dofs() == 1
(load_name,) = imported.definition.loads
step = fe.WorkCondition("bend", {load_name: fe.PressureParameters(0.01)})
imported.solver.add_step(step)
assert imported.solve()[0].converged
```

原模型有一个压力载荷，导入后名称由文件中的载荷形式和目标生成。含多种载荷的模型应逐项检查 `imported.definition.loads.items()` 中的名称和类型。要保留原工况树和目标值，使用 `.tfea` 存档。

### 记录、网格视图和工作模型

| 层次       | 类型与持有关系                                                                                                                                    | 方法和用途                                                                                                                                                                                                         |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 文档       | `FeaInp` 按值持有 `RecordList`，列表按顺序独占每个 `InpRecord`                                                                                    | [`text::parse()`](../../src/kernel/inp/parse.cpp) 生成记录树。`emplace<T>()` 追加记录，`select<T>()` 借用本层匹配的记录，`to_text()` 按顺序输出                                                                    |
| 关键字记录 | [`InpRecord`](../../src/include/inp/records.h) 是记录基类。`RawRecord` 保存原文，`NamedRecord` 增加名称，`NamedBlock` 继承后再持有子 `RecordList` | `get_keyword()`、`get_known_parameters()`、`get_header_values()` 和 `get_data_lines()` 描述关键字。`bind_source()` 保存原文和初始渲染结果，`get_extra_option()` 查询额外选项，`to_text()` 对保持原样的记录复用原文 |
| 作用域     | `inp::Part`、`Material`、`Assembly`、`Instance`、`Step` 继承 `NamedBlock`                                                                         | 在各自的 `m_content` 中保存节点、材料卡、实例放置、步骤条件等记录。`inp::Instance::get_transform_matrix()` 将文件中的放置数据转换为齐次变换矩阵                                                                    |
| 网格       | [`inp::Mesh`](../../src/include/inp/mesh.h) 借用同层的 `Nodes`、`Elements`、`NodeSet`、`ElementSet`、`Surface` 和 `SolidSection`                  | `get_node_labels()` 与 `get_coordinates()` 按输入顺序返回标签和 `[N,3]` 双精度坐标。`get_node_set_labels()`、`get_element_set_labels()` 展开重复或嵌套集合并排序去重                                               |
| 模型       | [导入器](../../src/kernel/inp/import.cpp) 将标签与选区转换为独立定义                                                                              | `to_part()` 或 `to_controller()` 完成后可以释放源文档。直接使用 `Mesh` 或 `select<T>()` 时，应保留源记录，改动记录列表后重新建立视图                                                                               |

`NodeSet` 与 `ElementSet` 共同继承 `LabelSet`。`get_numeric_labels()` 处理单条记录中的数字标签和 `generate` 区间，跨记录名称引用由 `Mesh` 解析。文件中的节点标签允许跳号，导入时按节点行顺序建立零起始下标。例如标签序列 `[10, 20, 40, 90]` 中，标签 `40` 对应节点下标 `2`。曲面则将原单元标签转换成块名和块内行号，`S1` 对应局部面号 `0`。

## INP 转换范围

-   **显式装配**沿用文件中的实例变换。对于纯零件文件，默认给每个零件建立同名的单位放置实例。装配节点用于恢复参考点。支持的耦合、零位移边界和载荷选区进入定义树。`*Step` 中的分析设置、载荷历程和目标数值留在文档层。
-   **网格和材料**支持 `C3D4`、`C3D6`、`C3D8`、`C3D10`、`C3D15`、`C3D20`。`*Elset` 可用于材料分区、曲面和体力选择。每项体力选择应覆盖完整的实体单元块。导出时单元编号会重新生成，材料可以逐单元变化，每个单元内的积分点常数需一致。重叠材料和独立附加能量宜保留在原生模型中。
-   **工况路径**由[导出器](../../src/kernel/inp/export.cpp) 按注册顺序写成连续工况链，从第二步开始，父工况必须是前一步。有分支时先选一条路径建立单独的作业。导出选项默认是 `nlgeom=True`、`initial_increment=0.1`、`minimum_increment=1e-6`、`maximum_increment=0.1`、`maximum_increments=1000`。带载荷时需为每步提供对应参数。
-   **导出参数**的来源取决于调用入口。C++ 的 `from_controller()` 优先使用已初始化的工作装配，初始化前按定义创建临时装配。Python 的 `FeaInp.from_controller()` 由 [`controller._native()`](../../python/torchfea/controller.py) 使用持久定义和已注册工况构建导出输入。跨语言核对时，先确保定义中的几何与材料参数是要导出的版本。
-   **弹簧与单分量惩罚**可导出为连接单元，刚度需为正且各步相同。`native_interactions=True` 允许把罚关节转换成理想连接器。接触导出为切向自由滑动的硬接触。连接方式和接触定律的改变会影响求解结果，原罚参数需在导回时重新配置。

具体材料卡、材料参数换算关系、用户材料子程序和交互条件见 [INP 映射说明](../design/INP.md)。文件读取与原文回写只经过记录层，成功写回代表记录可保留。进行原生求解前，将文档转换为控制器，检查零件、实例和工况，再核对一次求解结果。

## 转换重构前的模型

旧版 Python 或 C++ 导出的模型 `.npz` 通过独立的 [`compat` 模块](../../modules/compat/README.md) 导入。以下使用仓库自带的测试文件。

```python
from pathlib import Path

import torchfea as fe

old = Path("modules/compat/tests/hash-model.npz")
converted = fe.compat.load_legacy_model(old, devices="cpu")
assert converted.solver.get_step_names() == ["legacy"]
destination = Path("build/example/manual/converted.tfea")
destination.parent.mkdir(parents=True, exist_ok=True)
converted.save_model(destination)
```

[`read_model_data()`](../../modules/compat/numpy_archive.cpp) 通过 `model_hash.npy` 识别旧版文件结构，解析 `data.npy` 中的控制器记录。`load_legacy_model()` 恢复已启用的组件、材料分区和静力选项，原载荷数值合并到根工况 `legacy`。逐积分点材料场由旧版 `[积分点, 单元]` 排列转为 `[单元, 积分点]`，各点对应的数值保持一致。

该入口迁移模型输入。旧结果、运行缓存和 CAD 数据保留在原文件中，转换后调用 `converted.solve()` 得到新结果。若构建时关闭了 `TORCHFEA_ENABLE_COMPAT`，使用启用该模块的库执行一次转换，之后可直接加载 `.tfea`。
