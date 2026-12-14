# Python 接口

`import torchfea as fe` 提供建模、静力求解和灵敏度分析。求解由 [C API](CAPI.md) 调用 C++ 内核完成。Python 使用 `ctypes`，张量通过 ATen 句柄传递，保留 PyTorch 计算图。包内的 `.pyi` 和 `py.typed` 为编辑器提供补全。

## 模块层级

载荷、材料、单元等组件按类别直接放在 `torchfea` 下。使用时可以从分组选择类型，也可以从具体模块导入。

```python
import torchfea as fe
from torchfea.loads.pressure import PressureDefinition
from torchfea.materials import LinearElasticDefinition, LinearElasticParameters

steel = LinearElasticDefinition(LinearElasticParameters(E=210000.0, nu=0.3))
block = fe.elements.C3D4Definition([[0, 1, 2, 3]], steel)
load = PressureDefinition("beam", "top")
step = fe.WorkCondition("bend", {"pressure": fe.loads.PressureParameters(0.04)})
```

| 分组     | 常用入口                                   | 具体模块                                      |
| -------- | ------------------------------------------ | --------------------------------------------- |
| 装配     | `fe.assembly.InstanceDefinition`           | `torchfea.assembly.instance`                  |
| 载荷     | `fe.loads.PressureDefinition`              | `torchfea.loads.pressure`                     |
| 材料     | `fe.materials.LinearElasticDefinition`     | `torchfea.materials.linear_elastic`           |
| 单元     | `fe.elements.C3D20Definition`              | `torchfea.elements.dimension3.c3d20`          |
| 约束     | `fe.constraints.CoupleDefinition`          | `torchfea.constraints.couple`                 |
| 边界条件 | `fe.boundarys.BoundaryConditionDefinition` | `torchfea.boundarys.boundary_condition`       |
| 静力求解 | `fe.solver.StaticImplicitSolver`           | `torchfea.solver.static.solver`               |
| 灵敏度   | `fe.solver.StaticSensitivityAnalyzer`      | `torchfea.solver.static.sensitivity_analyzer` |
| 拓扑建模 | `fe.topology.WeightedMaterialDefinition`   | `torchfea.topology.weighted_material`         |

每种组件的定义、参数和本体放在同一个模块。例如 `torchfea.loads.pressure` 提供 `PressureDefinition`、`PressureParameters` 和 `Pressure`。`fe.PressureDefinition` 和 `fe.loads.PressureDefinition` 指向同一个类。零件、曲面和 INP 分别使用 `fe.part`、`fe.surface` 和 `fe.inp`。

## 使用已有构建

在含 PyTorch 2.9.1 的 Python 3.12 或更高版本环境中，从仓库根目录构建。CMake 3.20 及以上版本和 C++20 编译器可用。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_PYTHON=ON
cmake --build build/native --target torchfea_python --config Release --parallel 4
export PYTHONPATH="$PWD/build/native/python"
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/pressure-python cpu
```

PowerShell 可用 `$env:PYTHONPATH = "$PWD/build/native/python"`。直接开发 Python 源码时，把 `PYTHONPATH` 指向仓库的 `python` 目录，绑定会在包目录以及 `build/vscode`、`build/native`、`build/capi-release` 中查找动态库。环境变量 `TORCHFEA_LIBRARY` 可指定完整的库文件路径，优先级最高。

也可以安装到当前环境。已装好 PyTorch、CMake、setuptools 和 wheel 时执行以下命令。

```sh
python -m pip install --no-build-isolation -e .
```

修改 Python 源码后，可编辑安装会直接使用新源码。修改 C++ 后需重新构建动态库并重启 Python 进程。安装时可用 `TORCHFEA_BUILD_DIRECTORY` 指定专用的 CMake 缓存目录。绑定使用 PyTorch 的内部 `torch._C._aoti` 张量接口，请保持编译和运行环境的 PyTorch 版本及 ABI 匹配。

## 从 CAD 创建悬臂梁

[悬臂梁示例](../example/python/cantilever_beam.py) 从 `torchfea_cad.CADHistory` 创建矩形梁，一个建模历史生成一个 `PartDefinition`，零件名称在调用 `assembly.add_part(part, "beam")` 时指定。已将 `torchfea_cad` 放在相邻目录时，可以从 TorchFEA 仓库根目录运行以下命令。

```sh
python -m pip install -e ../torchfea_cad
python example/python/cantilever_beam.py
```

模型采用 mm、N、MPa。梁沿 X 轴延伸 100 mm，截面为 10 × 10 mm，弹性模量为 210000 MPa，泊松比为 0.3。调用 `cad.mesh(order=2)` 后，将材料赋给原始 C3D4 单元块。构建时内核将单元升阶为 C3D10，并补齐两端节点集中的中点。左端固定，右端截面刚性耦合到中心参考点，在参考点沿负 Z 方向施加 100 N 的力。

默认使用 CPU。终端输出参考点的 Z 向位移，预期约为 `-0.19 mm`。CAD 历史、模型、静力结果、节点位移和日志保存在 `build/example/output/cantilever_beam/`。安装 PyVista 后可运行以下命令查看位移云图。

```sh
python example/python/view_result.py build/example/output/cantilever_beam/cantilever.tfea
```

## 转换旧模型

`controller = fe.compat.load_legacy_model("model.npz", devices="cpu")` 读取带 `data` 和 `model_hash` 的旧模型，创建名为 `legacy` 的根工况。调用 `controller.save_model("model.tfea")` 保存新格式。转换范围和材料参数顺序见[兼容模块](../modules/compat/README.md)。

## 从 INP 导入单个零件

```python
import torchfea as fe

part = fe.FeaInp.from_inp("example/models/pressure_c3d4.inp").to_part("final_model")
assembly = fe.AssemblyDefinition()
assembly.add_part(part, "final_model")
assembly.add_instance(fe.InstanceDefinition("final_model"), "final_model-1")
```

`to_part(name)` 按 INP 中的零件名称精确匹配，返回可编辑的 `PartDefinition`，保留网格、材料、零件集合和曲面。名称不存在时抛出 `KeyError`。示例使用这个方式导入零件，随后在 Python 中创建参考点、耦合、边界和压力。

## 从 INP 导入整个模型并求解

[完整压力示例](../example/python/pressure_test.py) 还包含日志、节点位移、灵敏度和 CSV 导出。示例启动四个工作线程，默认设备列表为 `["cpu", "cpu", "cuda", "cuda"]`。第三个命令行参数控制后两个线程的设备，传 `cpu` 即可在纯 CPU 环境运行。四条独立路线各自从零载荷加载到 0.04 kPa，再继续到 0.06 kPa。日志记录全部八个任务，示例导出第一条路线的最终结果和转角灵敏度。下面的简化示例只配置一个 CPU 工况。

```python
import torchfea as fe

controller = fe.from_inp("example/models/pressure_c3d4.inp")
controller.solver = fe.solver.StaticImplicitSolver(tolerance=1e-8, worker_devices=["cpu"])
load = next(iter(controller.definition.loads))
controller.solver.add_step(fe.WorkCondition("pressure", {load: fe.loads.PressureParameters(0.06)}))

controller.save_model("pressure.tfea")
result = controller.solve()[0]
result.save("pressure.tres")
gc = result.gc
if result.converged and gc is not None:
    assembly = controller.assembly
    start, end = assembly.get_rgc_slice("final_model-1")
    displacement = assembly.gc_to_rgc(gc)[start:end].reshape(-1, 3)
    assembly.prepare()
    assembly.apply(None, result.work_condition, result.factor)
    force = assembly.assemble_rgc_force(gc)[start:end].reshape(-1, 3)
```

`fe.FeaInp.from_inp(path).to_controller()` 与 `fe.from_inp(path)` 等价。导入后自行注册工况。导出使用 `fe.FeaInp.from_controller(controller).to_inp(path)`。模型和结果分别用 `fe.load_model(path)`、`fe.solver.StaticResult.load(path)` 读回。

## 直接建模

注册具名对象的 `add_*` 方法先传实体，再传可选名称。省略名称时返回自动分配的名称，已有名称会被跳过。例如 `base = part.add_node_set([0, 1, 2])` 返回 `NodeSet_0`，可直接传给边界条件。显式指定名称时写作 `part.add_node_set([0, 1, 2], "base")`。

这个单元模型只保留参考点绕 y 轴的转动自由度。节点索引、块内行号、面号和分量均从零开始。此处 `2` 表示 Abaqus 的 S3 面。

```python
import torchfea as fe

controller = fe.FEAController()
assembly = controller.definition
nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
part = fe.PartDefinition(fe.PartParameters(nodes))
material = fe.materials.NeoHookeanDefinition(fe.materials.NeoHookeanParameters(mu=0.45, kappa=4.5))
block = fe.elements.C3D4Definition([[0, 1, 2, 3]])
block.add_material(material, "matrix")
part.add_element(block, "solid")
part.add_node_set([0, 1, 2], "base")
part.add_node_set([3], "tip")
part.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "face")

assembly.add_part(part, "P")
assembly.add_instance(fe.InstanceDefinition("P"), "ins")
assembly.add_reference_point(fe.ReferencePointDefinition(fe.ReferencePointParameters([1, 0, 1])), "rp")
assembly.add_constraint(fe.constraints.CoupleDefinition("ins", "tip", "rp"), "coupling")
assembly.add_boundary(fe.boundarys.BoundaryConditionDefinition("ins", "base"), "fixed")
assembly.add_boundary(fe.boundarys.BoundaryConditionRpDefinition("rp", [0, 1, 2, 3, 5]), "hinge")
assembly.add_load(fe.loads.PressureDefinition("ins", "face"), "load")
controller.solver.add_step(fe.WorkCondition("first", {"load": fe.loads.PressureParameters(0.01)}))
controller.solver.add_step(fe.WorkCondition("second", {"load": fe.loads.PressureParameters(0.02)}), parent="first")
controller.solver.add_step(fe.WorkCondition("release", {"load": fe.loads.PressureParameters(0.0)}), parent="first")
results = controller.solve()
```

对 CAD 返回的 `PartDefinition`，可以先调用 `part.get_element("C3D4").add_material(material, "matrix")`。指定 `element_indices=[0, 2]` 可只给第 0、2 行分配材料。各材料作用范围可以重叠，所有单元在构建前都必须分配材料。多材料模型通过 `get_material(name)` 访问指定材料。曲面可以用 `add_group(block_name, rows, face)` 继续加入其他块的面。

每个工况保存所有载荷的绝对目标值。省略 `parent` 或传 `None` 会创建独立根工况。要从某个工况继续加载，请显式指定 `parent`。`controller.solve(gc0)` 可传入初始广义坐标。结果按注册顺序返回，也可用 `controller.solver.get_result("first")` 查询。跳过的工况可能没有 `gc`。`result.backend` 记录该工况使用的线性求解器。`controller.solver.get_linear_solver_backend()` 按注册顺序返回最后一个有解向量的工况所用的后端，尚无结果时返回 `"not_run"`。

| 层次       | 访问方式                                              | 作用                                                                                                            |
| ---------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Definition | `controller.definition.get_load("load")`              | 编辑下次构建使用的持久定义。载荷定义只选择作用对象                                                              |
| 工作本体   | `controller.assembly.get_part("P")`                   | 读取和修改本次构建的工作参数，定义树按只读使用                                                                  |
| Parameters | `part_model.set_parameters(fe.PartParameters(nodes))` | 工作参数保留显式赋值的计算图。初始参数从定义独立复制并 detach                                                   |
| 参考几何   | `part_model.get_reference_nodes()`                    | 根据当前节点参数计算参考坐标，包含升阶中点                                                                      |
| 工况参数   | `result.work_condition.load_parameters`               | 用 `step.set_load_parameters(name, parameters)` 设置目标。施加工况后用 `load.get_parameter_values()` 查询当前值 |

`controller.initialize()` 根据当前定义创建 CPU 本体并分配自由度。首次 `controller.solve()` 自动初始化，之后复用本体和工作参数。现有 Part 可更新同尺寸的节点坐标。改变节点数量时，更新 `controller.definition` 中的 Part 定义并调用 `controller.initialize()` 创建新的 Assembly。此时原本体、运行态视图和求解结果失效。

`assembly.get_initial_gc()` 返回 CPU 零初值。`assembly.get_rgc_slice(name)`、`assembly.gc_to_rgc(result.gc)` 和 `assembly.get_instance(name).nodes` 可直接查询位移和参考坐标。求解时根据 `worker_devices` 创建数值缓存，求解结束后释放。灵敏度分析在 CPU 上独立准备装配，从每个结果的工况恢复载荷参数。

初始化后即可查询自由度分配。下例中 `instance_name` 为实例名，`block_name` 为该实例所属 Part 中的单元块名。

```python
assembly = controller.initialize()
instance = assembly.get_instance(instance_name)
num_rgc = assembly.get_num_rgc_dofs()
num_gc = assembly.get_num_gc_dofs()
start, end = instance.get_rgc_slice()
local = instance.get_part().get_element(block_name).get_local_rgc_indices()
rgc_ids = instance.get_element_rgc_indices(block_name)
gc_ids = instance.get_element_gc_indices(block_name)
```

三个编号张量都是 CPU 副本，形状为 `[单元, 节点, 3]`。固定、从属和未激活分量的 `gc_ids` 为 `-1`。读取完整单元位移可用 `assembly.gc_to_rgc(result.gc)[rgc_ids]`。

实例、参考点、载荷、约束和边界均可用 `get_num_rgc_dofs()` 查询自身占用的区间长度。约束的 `get_input_dofs()`、`get_output_dofs()` 分别返回驱动、从属分量的 RGC 编号。边界的 `get_output_dofs()` 返回固定分量的 RGC 编号。

计算应力、力或势能时，调用 `controller.assembly.prepare()` 在现有组件上准备 CPU 计算数据。此方法无需参数，求解设备由 `StaticOptions.worker_devices` 指定。计算力或势能前，调用 `assembly.apply(parent, result.work_condition, result.factor)` 恢复载荷。根工况的 `parent` 传 `None`，子工况传父工况的 `work_condition`。

## 多根工况的初始 GC

`controller.solve(gc0=...)` 和 `controller.solver.solve(assembly, gc0=...)` 都接受按根工况名称索引的字典。每个值必须是有限的一维 `torch.float64` 张量，长度等于当前模型的独立自由度数。复用历史结果前，请确认自由度排列一致。

```python
controller.solver.add_step(fe.WorkCondition("other", {"load": fe.loads.PressureParameters(0.03)}))
previous = controller.solver.get_result("first").gc
results = controller.solve(gc0={"first": previous})
```

这里 `first` 使用已有解，`other` 从零启动。`second` 和 `release` 都继承本次 `first` 的收敛解。指定子工况或未知名称会报错。传单个张量会给所有根使用同一初值，省略或传空字典时所有根都从零启动。初值只影响本次求解的位移猜测，载荷插值仍按原工况树执行。

## 超弹性材料

与 `NeoHookean` 一样，材料通过定义添加到单元块，例如 `fe.materials.NeoHookeanLnJDefinition(fe.materials.NeoHookeanLnJParameters(mu=0.45, kappa=4.5))`。工作本体上的 `element.get_material("matrix").set_parameters(...)` 保留计算图。修改后，请在直接计算前重新调用 `assembly.prepare()`。

| 材料            | 参数顺序                                                                   |
| --------------- | -------------------------------------------------------------------------- |
| `NeoHookeanLnJ` | `mu, kappa`，体积能使用 `log(J)` 的平方                                    |
| `MooneyRivlin`  | `c10, c01, kappa`                                                          |
| `Yeoh`          | `c1, c2, c3, kappa`                                                        |
| `Gent`          | `mu, Jm, kappa`                                                            |
| `ArrudaBoyce`   | `mu, N, kappa`                                                             |
| `Ogden`         | `mu, alpha, kappa`，前两项为标量或等长的一维展开系数，`alpha` 各项必须非零 |

这六种材料的空间参数可用标量或可广播到 `[单元数, 积分点数]` 的张量。分区时单元数取该材料实际覆盖的行数。一维向量优先匹配积分点，逐单元指定建议显式使用 `[单元数, 1]`。Ogden 的 `mu` 和 `alpha` 表示展开项。这些材料都支持 `.tfea` 和 [INP 转换](INP.md#材料与单元)。`ArrudaBoyceDefinition(parameters, abaqus_volume=True)` 使用 Abaqus 八链模型的体积能，默认值为 `False`，使用二次体积能。

## 面拓扑与三角网格

构建 Part 本体时，内核在所有单元块中统计每个面的出现次数。只出现一次的面组成 `part_extern`，包括封闭空腔的壁面。这里比较面上的全部节点编号，忽略绕序。坐标重合但编号不同的面仍分别保留。`part_extern` 是保留名称，直接用于载荷、接触或查询，无需在 PartDefinition 中添加。

```python
part = controller.assembly.get_part("P")
faces = part.get_element("solid").get_surface_nodes()
skin = part.get_surface("part_extern")
groups = skin.definition.groups
triangles = skin.get_triangle_mesh()
points = part.get_reference_nodes()[triangles]
```

`faces[i]` 给出第 i 个面的单元局部节点顺序，`faces[0]` 对应 S1。`groups` 给出块名、块内行号和面号。普通命名曲面也提供同样的三角网格查询。T3、Q4、T6、Q8 分别拆成 1、2、4、6 个三角形。

`get_triangle_mesh()` 返回形状为 `[三角形数, 3]` 的 int64 零件节点索引。初始化后即可查询 CPU 索引。`part.get_reference_nodes()` 包含升阶后的节点。上例中的 `points` 形状为 `[三角形数, 3, 3]`，保留坐标计算图。

## 高斯点与后处理

`element.get_gaussian_points()` 返回局部参考坐标，形状为 `[单元数, 积分点数, 3]`，支持自动升阶和节点求导。初始化后可直接查询。调用 `assembly.prepare()` 后，查询会复用准备好的参考几何。

以下代码接续直接建模示例。先将已有解从 GC 展开为 RGC，再把实例位移转到零件局部坐标。形函数、参考体积权重、变形梯度、应变能密度和第一类 Piola 应力按相同的积分点顺序返回。

```python
assembly = controller.assembly
assembly.prepare()
instance = assembly.get_instance("ins")
part = instance.get_part()
block = part.get_element("solid")
result = controller.solver.get_result("second")
assembly.apply(controller.solver.get_step("first"), result.work_condition, result.factor)
rgc = assembly.gc_to_rgc(result.gc)
u = instance.get_local_displacement(rgc)
points = block.get_gaussian_points() @ instance.get_rotation_matrix().T + instance.get_translation()
shape = block.get_shape_functions()  # [q, node]
weights = block.get_weights()         # [element, q]
F = block.get_deformation_gradient(u)
P = block.get_first_piola_stress_from_gradient(F)
density = block.get_strain_energy_density(u)
energy = (density * weights).sum()
```

`F` 和 `P` 均为零件局部坐标下的 `[element, q, 3, 3]` 张量。输入位移应覆盖升阶后的全部节点，并放在 CPU 上。应变能密度和应力已包含同一单元上叠加的各材料贡献。`assembly.get_free_rgc_indices()[i]` 给出第 `i` 个 GC 对应的完整坐标索引，适合对照载荷 Jacobian 的行号。

`part.get_node_sets()` 和 `part.get_surface_connectivity("face")` 使用当前零件的编号，包含自动升阶生成的中间节点。`instance.get_nodes(rows)` 按给定的零件节点顺序返回装配坐标，`instance.get_node_rgc_indices(rows)` 返回对应的展平索引。`block.get_nodal_volumes()` 返回参与积分的局部节点编号及其体积权重。

### 材料与组件贡献

下面的材料覆盖整个单元块。材料只覆盖部分单元时，传入该材料对应的变形梯度行。

```python
material = block.get_material("matrix")
density = material.strain_energy_density_C3(F)
stress, tangent = material.material_Constitutive_C3(F)
load = assembly.get_load("load")
internal = instance.get_force_and_tangent(rgc)
external = load.get_force_and_tangent(rgc)
element_force = block.get_force(u)
```

`get_force` 返回 `ForceContribution(indices, values)`。`get_force_and_tangent` 返回 `ForceAndTangent(force, indices, values)`，其中后两项为切线的 COO 索引和系数。将重复索引上的值相加，再用实例贡献减去载荷贡献，即可重建完整坐标下的装配结果。[回归测试](../tests/python/test_contributions.py)演示了力、切线和势能的逐项对照。

`assembly.is_prepared()` 表示最近一次准备是否成功。`prepare()` 会清除已施加的工况。用 `load.has_parameters()` 确认工况已绑定，用 `load.get_parameter_values()` 读取与 Jacobian 列顺序一致的载荷值。

## 拓扑建模

`torchfea.topology` 的类型也可以从 `torchfea` 直接导入。以下示例将一个 C3D8 块交给 `order=2` 的 Part，升阶为 C3D20 后有 27 个积分点。权重和惩罚系数接受标量、`[E,1]` 或 `[E,Q]`，按完整单元块的行顺序输入。插值公式由调用方指定。

```python
import torch
import torchfea as fe

rho = torch.linspace(0.4, 0.9, 27, dtype=torch.double).reshape(1, 27)
matrix = fe.materials.LinearElasticDefinition(fe.materials.LinearElasticParameters(10.0, 0.3))
block = fe.elements.C3D8Definition([list(range(8))])
ratio = fe.topology.WeightedMaterialParameters(1e-4 + (1 - 1e-4) * rho.pow(3))
penalty = fe.topology.FSkewPenaltyParameters(0.2 * (1 - rho).square())
block.add_material(fe.topology.WeightedMaterialDefinition(matrix, ratio), "matrix")
block.add_energy(fe.topology.FSkewPenaltyDefinition(penalty), "void")
```

`block.get_energy("void")` 查询定义，`block.delete_energy("void")` 删除定义。单元可以只注册独立能量项。原材料的应力和能量密度只包含材料贡献，单元的总势能、力和刚度还包括独立能量项。求导时，从回调传入的装配副本取得单元块，再设置材料比例和惩罚系数。

```python
def apply_design(assembly, rho):
    solid = assembly.get_part("cube").get_element("body")
    solid.get_material("matrix").parameters = fe.topology.WeightedMaterialParameters(
        1e-4 + (1 - 1e-4) * rho.pow(3)
    )
    solid.get_energy("void").parameters = fe.topology.FSkewPenaltyParameters(
        0.2 * (1 - rho).square()
    )
```

求解后，`solid.get_material("matrix").get_material()` 取得被包装的材料本体。先调用 `controller.assembly.prepare()` 准备参考体积权重。`get_volume_fraction(rho)` 使用原始物理密度和选区的参考体积权重。准备后通过 `get_material("matrix").get_material_ratio()`、`get_energy("void").get_penalty_factor()` 和 `get_shape_hessians()` 查询有效权重、惩罚系数和物理坐标下的形函数二阶导数。详见[完整测试](../modules/topology/tests/test_topology_bindings.py)和[拓扑建模文档](TOPOLOGY.md)。

## 灵敏度

以下代码接续直接建模示例。每次求导时，`apply_design` 接收临时 CPU 装配副本和可求导的设计张量。请从传入的 `assembly` 取得组件，用 `set_parameters()` 重新连接计算图。参数值应与求解时一致。设计值变化时，先更新 `controller.assembly` 的参数并重新求解。

`objective` 从各工况状态读取装配、广义坐标和所选载荷的 Jacobian，返回单个标量张量。目标函数中的装配及其子组件只读。两个回调中的装配视图都仅在各自的回调期间有效。通过视图读取 `.definition` 时，Python 按需复制所查询组件的定义。回调对副本的写入只用于本次求导，即使回调或装配准备失败，原模型的参数、缓存和已施加的工况也保持原状。

```python
design = controller.assembly.get_part("P").nodes
analyzer = controller.sensitivity_analyzer

def apply_design(assembly, nodes):
    assembly.get_part("P").set_parameters(fe.PartParameters(nodes))

def objective(states):
    state = states["second"]
    start, _ = state.assembly.get_rgc_slice("rp")
    return state.assembly.gc_to_rgc(state.gc)[start + 4]

jacobians = analyzer.get_jacobian(["first", "second"], ["load"])
gradient = analyzer.get_sensitivity("second", design, apply_design, objective)
jacobian_gradient = analyzer.get_jacobian_sensitivity(
    ["first", "second"], ["load"], design, apply_design,
    lambda states: sum(state.jacobian["load"].square().sum() for state in states.values()),
)
```

`get_jacobian` 一次提交整组工况与载荷，同一工况的多个载荷共用刚度矩阵分解。返回的字典依次按工况名、载荷名索引。Jacobian 的行对应约化广义坐标，列对应载荷参数。物理转角应在 `gc_to_rgc` 后按完整坐标切片读取。普通目标使用传入的张量计算，避免在求导前调用 `.item()` 或 `.detach()`。Python 支持自定义设计施加和目标函数。载荷、材料、单元的具体实现由已绑定的内核类型提供。
