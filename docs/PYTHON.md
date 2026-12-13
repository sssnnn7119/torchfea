# Python 接口

`import torchfea as fe` 提供建模、静力求解和灵敏度分析。求解由 [C API](CAPI.md) 调用 C++ 内核完成。Python 使用 `ctypes`，张量通过 ATen 句柄传递，保留 PyTorch 计算图。包内的 `.pyi` 和 `py.typed` 为编辑器提供补全。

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
    runtime = controller.assembly.get_runtime(result.execution_device)
    gc = gc.to(runtime.device)
    start, end = runtime.get_rgc_slice("final_model-1")
    displacement = runtime.gc_to_rgc(gc)[start:end].reshape(-1, 3)
    force = runtime.assemble_rgc_force(gc)[start:end].reshape(-1, 3)
```

`fe.FeaInp.from_inp(path).to_controller()` 与 `fe.from_inp(path)` 等价。导入后自行注册工况。导出使用 `fe.FeaInp.from_controller(controller).to_inp(path)`。模型和结果分别用 `fe.load_model(path)`、`fe.StaticResult.load(path)` 读回。

## 直接建模

这个单元模型只保留参考点绕 y 轴的转动自由度。节点索引、块内行号、面号和分量均从零开始。此处 `2` 表示 Abaqus 的 S3 面。

```python
import torchfea as fe

controller = fe.FEAController()
assembly = controller.definition
nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
part = fe.PartDefinition(fe.PartParameters(nodes))
material = fe.materials.NeoHookeanDefinition(fe.NeoHookeanParameters(mu=0.45, kappa=4.5))
block = fe.elements.C3D4Definition([[0, 1, 2, 3]])
block.add_material(material, "matrix")
part.add_element(block, "solid")
part.add_node_set("base", [0, 1, 2])
part.add_node_set("tip", [3])
part.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "face")

assembly.add_part(part, "P")
assembly.add_instance(fe.InstanceDefinition("P"), "ins")
assembly.add_reference_point(fe.ReferencePointDefinition(fe.ReferencePointParameters([1, 0, 1])), "rp")
assembly.add_constraint(fe.constraints.CoupleDefinition("ins", "tip", "rp"), "coupling")
assembly.add_boundary(fe.boundarys.BoundaryConditionDefinition("ins", "base"), "fixed")
assembly.add_boundary(fe.boundarys.BoundaryConditionRpDefinition("rp", [0, 1, 2, 3, 5]), "hinge")
assembly.add_load(fe.loads.PressureDefinition("ins", "face"), "load")
controller.solver.add_step(fe.WorkCondition("first", {"load": fe.PressureParameters(0.01)}))
controller.solver.add_step(fe.WorkCondition("second", {"load": fe.PressureParameters(0.02)}), parent="first")
controller.solver.add_step(fe.WorkCondition("release", {"load": fe.PressureParameters(0.0)}), parent="first")
results = controller.solve()
```

对 CAD 返回的 `PartDefinition`，可以先调用 `part.get_element("C3D4").add_material(material, "matrix")`。指定 `element_indices=[0, 2]` 可只给第 0、2 行分配材料。各材料作用范围可以重叠，所有单元在构建前都必须分配材料。多材料模型通过 `get_material(name)` 访问指定材料。曲面可以用 `add_group(block_name, rows, face)` 继续加入其他块的面。

每个工况保存所有载荷的绝对目标值。省略 `parent` 或传 `None` 会创建独立根工况。要从某个工况继续加载，请显式指定 `parent`。`controller.solve(gc0)` 可传入初始广义坐标。结果按注册顺序返回，也可用 `controller.solver.get_result("first")` 查询。跳过的工况可能没有 `gc`。

| 层次 | 访问方式 | 作用 |
| --- | --- | --- |
| Definition | `controller.definition.get_load("load")` | 编辑下次构建使用的持久定义。载荷定义只选择作用对象 |
| 工作本体 | `controller.assembly.get_part("P")` | 读取和修改本次构建的工作参数，定义树按只读使用 |
| Parameters | `part_model.set_parameters(fe.PartParameters(nodes))` | 工作参数保留显式赋值的计算图。初始参数从定义独立复制并 detach |
| Runtime | `part_model.get_runtime("cpu")` | 访问已准备的几何和计算缓存。升阶中点只存在于运行时 |
| 工况参数 | `result.work_condition.load_parameters` | 查询该步的载荷目标值。载荷本体的 `parameters` 在未单独赋值时为 `None` |

`controller.build_assembly()` 创建本体并绑定父引用。`controller.initialize()` 还会为配置的设备准备运行时。每次 `controller.solve()` 都从定义重新构建，旧本体及运行时视图失效。要用修改后的工作参数直接求解，调用 `controller.solver.solve(controller.assembly)`。仅重建缓存可用 `controller.assembly.build_runtimes(["cpu"])`，之后需重新取得运行时。若要在某一工况下手动装配，先调用 `runtime.apply(None, result.work_condition)`。多工况下请明确选择需要的工况。

## 灵敏度

以下代码接续直接建模示例。每个工况的状态包含工作运行时和对应的广义坐标。回调只在分析期间借用工作本体和运行时。请在回调中使用传入的对象，目标函数返回单个标量张量。

```python
design = controller.assembly.get_part("P").nodes
analyzer = controller.sensitivity_analyzer

def apply_design(assembly, nodes):
    assembly.get_part("P").set_parameters(fe.PartParameters(nodes))

def objective(states):
    state = states["second"]
    start, _ = state.runtime.get_rgc_slice("rp")
    return state.runtime.gc_to_rgc(state.gc)[start + 4]

jacobians = analyzer.get_jacobian(["first", "second"], ["load"])
gradient = analyzer.get_sensitivity("second", design, apply_design, objective)
jacobian_gradient = analyzer.get_jacobian_sensitivity(
    ["first", "second"], ["load"], design, apply_design,
    lambda states: sum(state.jacobian["load"].square().sum() for state in states.values()),
)
```

Jacobian 的行对应约化广义坐标，列对应载荷参数。物理转角应在 `gc_to_rgc` 后按完整坐标切片读取。普通目标使用传入的张量计算，避免在求导前调用 `.item()` 或 `.detach()`。Python 支持自定义设计施加和目标函数。载荷、材料、单元的具体实现由已绑定的内核类型提供。
