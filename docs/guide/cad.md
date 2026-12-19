# 用 CAD 或三角边界生成一个零件

[English](cad.en.md) · [悬臂梁算例](../../example/python/cantilever_beam.py) · [零件与升阶](part.md)

`modules/cad` 使用 Gmsh 内置的 OpenCASCADE 创建实体，也可以直接从封闭三角网格生成四面体。每次网格划分返回一个零件，多个实体在零件内通过单元集区分。

## 安装与运行

运行 `python -m pip install torchfea` 或在仓库根目录运行 `python -m pip install -e .`，pip 会在 Linux x86-64、Windows x64 和 macOS 上自动安装 Gmsh 4.15。Linux 和 Windows ARM64 缺少对应的 [Gmsh wheel](https://pypi.org/project/gmsh/4.15.2/#files)，使用 CAD 时需自行提供同架构、启用 OCC 的 Gmsh 4.15.x 动态库。Linux 上部分 SDK 还需要系统的 `libGLU.so.1`。

- `TORCHFEA_GMSH_LIBRARY` 指定完整动态库路径，优先级最高。路径错误会直接报错。
- Python 会查找当前环境安装的 Gmsh。设置了 `GMSH_ROOT` 时优先使用该 SDK 目录。原生代码也会检查 `CONDA_PREFIX` 和系统动态库搜索路径。
- 常用文件名为 `libgmsh.so.4.15`、`libgmsh.4.15.dylib` 和 `gmsh-4.15.dll`。动态库无需和 TorchFEA 放在同一目录。

CMake 目标 `torchfea_cad` 包含在缺省构建中。外部 C++ 程序通过 `target_link_libraries(app PRIVATE torchfea_cad)` 链接。C 接口集成在 `torchfea_capi`。不需要 Python 运行时或单独安装 OCC。首次预览、导出 STEP 或划分网格时才加载 Gmsh。进程内的 CAD 调用串行执行。若应用已自行初始化同一 Gmsh 库，应先结束该会话，以免覆盖应用的模型。

## 从实体建模

```python
import torchfea as fe

history = fe.cad.CADHistory(mesh_size=1.0)
beam = history.add_box(dx=20, dy=8, dz=4, name="beam")
hole = history.add_cylinder(x=10, y=4, z=-1, dz=6, radius=1.5)
history.cut(beam.id, hole.id)
history.add_surface_set("all", "skin")
history.save("beam.json")

part = history.mesh(order=2)
steel = fe.materials.LinearElasticDefinition(
    fe.materials.LinearElasticParameters(E=210000.0, nu=0.3)
)
part.get_element("C3D4").add_material(steel, "steel")
```

```cpp
#include "cad/history.h"

torchfea::cad::CADHistory history(1.0);
const auto beam = history.add_operation(torchfea::cad::Box(0, 0, 0, 20, 8, 4), "beam");
const auto hole = history.add_operation(torchfea::cad::Cylinder(10, 4, -1, 0, 0, 6, 1.5));
history.add_operation(torchfea::cad::Cut(beam, hole));
history.add_surface_set("all", "skin");
auto part = history.mesh(2);
```

支持长方体、楔体、圆柱、球、圆锥和圆环。布尔运算包括并、差、交与分割。平移、旋转、缩放和镜像返回新的操作 ID，旋转角用弧度表示。布尔运算和变换会消耗输入，后续应引用结果 ID。需要共形界面时先做 `fragment`。

`import_step(path)` 把 STEP 文本嵌入历史，`export_step(path)` 输出最终实体。`CADHistory.load(path)` 读取本模组的 JSON。该文件独立于求解器的 `.tfea`，后者只需保存生成的有限元定义。旧版独立包的 JSON 不属于此格式。

## 网格与集合

`preview()` 返回三角网格，`surface_tags` 给出每个三角形在最终几何上的面标签。几何变化后应重新确认标签。调用 `mesh_data()` 可在转为零件前获取坐标、连接关系与单元分区，再调用 `to_part(order=2)`。直接调用 `mesh(order=2)` 可跳过中间查询。两条路径都生成线性 C3D4 块，材料由调用方添加，升阶发生在构建运行时时。

| 选择方法 | 可用选择器 | 结果 |
| --- | --- | --- |
| `add_node_set` | `cad:vertex:1`、`cad:curve:1`、`cad:surface:1`、`all` | 局部节点行号 |
| `add_element_set` | `cad:volume:1`、`all` | `MeshData.element_sets` 中的 C3D4 局部行号 |
| `add_surface_set` | `cad:surface:1`、`all` | 曲面和对应的 `surface_<名称>_nodes` |

Gmsh 标签与 TorchFEA 的零基行号不同。`extern` 包含仅属于一个四面体的面，包括空腔壁。分割界面由两侧共享，显式选择该界面会得到两侧的面。单元集留在网格结果中用于分区赋材。自动生成的 `part_extern` 由内核管理。

## 从封闭三角网格生成带空腔的实体

```python
outer = fe.cad.CADHistory(mesh_size=0.5)
outer.add_box(dx=2, dy=2, dz=2)
shell = outer.preview()
boundary = fe.cad.CADBoundary()
boundary.set_exterior(shell, "outer")
boundary.add_cavity(fe.cad.TriangleMesh(shell.nodes * 0.5 + 0.5, shell.triangles), "inner")
part = boundary.mesh(0.5)
```

每个壳体使用自己的 `[N,3]` 浮点坐标与 `[T,3]` 零基整数三角形。壳体应封闭、无自交，空腔应完全位于外壳内且彼此分离。输入三角形直接交给 Gmsh，网格尺寸控制内部剖分。输出保留同名曲面和节点集。默认名称为 `surface_0_All`、`surface_1_All` 等。网格生成不参与自动微分，需要灵敏度时在生成后的 Part 参数上建立计算图。
