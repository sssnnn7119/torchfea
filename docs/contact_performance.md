# 接触计算的内存与性能

`Contact` 和 `ContactSelf` 保持原有高斯点对积分、搜索半径、初始法向排除规则、
罚函数参数和 `g(D) f(M) h(L)` 势能。残余力和切线通过手动链式求导计算。
结果仍然是普通张量形式的 COO 索引和值，计算过程中不构造 PyTorch 稀疏矩阵。

## 计算流程

1. 两表面接触直接在两个 KD-tree 之间搜索，避免生成随后被丢弃的同侧配对。
2. 分批判断候选对是否有效，不保留全部候选对的高斯点组合张量。
3. 每批仅计算有效配对涉及的唯一单元的一阶、二阶导数。
4. 通过三个标量 `D, M, L` 组合势能导数，避免同时构造多个大型高阶张量。
5. 只求残余力时不计算二阶导数，也不生成切线 COO 索引。
6. 需要计算图时，使用非重入 checkpoint：反向时重新计算该批的手动导数，
   不在前向保存每一批的全部中间结果。节点、位移、参数及参考积分面积的梯度均保留。

可以通过 `pair_batch_size: int = 256` 控制每个**导数批次**最多处理的面单元对：

```python
contact = torchfea.loads.Contact(
    "instance_a", "instance_b", "surface_a", "surface_b",
    pair_batch_size=128,
)
```

此外，每个导数批次的高斯点组合数量不超过 4096。例如 Q8×Q8 每个面单元对有 81 个高斯点组合，
因此实际每批最多处理 50 个面单元对。减小批次通常降低临时内存，但增加调度开销。
为了限制峰值，保留了批次循环；批次内部按单元、节点及高斯点向量化。

初始法向排除、有效对筛选和势能计算不分配大型二阶张量，因此使用独立的较大批次：
最多 65536 个面单元对，且最多 262144 个高斯点组合。
势能计算的表面位置、法向每次只计算一次，供所有批次复用。
这避免了接触尚未激活时，几十万个候选对按 256 对一批进行大量小张量计算。

最终 COO 输出和有效配对列表的空间仍随接触规模增长，不会因为分批而成为常数。
大量配对下，输出本身也可能是主要显存开销。

## 正确性检查

```bash
python -m pytest -q tests/model/test_contact.py
```

测试覆盖 T3、T6、Q4、Q8，两表面和自接触，混合表面插值，曲面法向，
多批次、空接触、全局索引偏移、势能/残余力/切线一致性，以及节点、位移和参数梯度。
自动微分只在测试中充当独立导数参照，生产残余力和切线仍是手动求导。
CUDA 可用时另检查 GPU 张量和反向计算。

流程整理时修复了两处旧实现问题：

- `Contact(if_onlyforce=True)` 原先在第一个批次后提前返回，导致其余有效配对漏算。
- `ContactSelf` 角度项的一阶导数混用了两侧高斯点索引；T6、Q8 曲面法向变化时，
  残余力及切线与原势能不一致。现在按照同一势能的正确导数计算。

## Benchmark

在项目根目录运行，先安装项目或设置 `PYTHONPATH=src`：

```bash
# CPU 单线程，两类接触，新旧版本对照
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --surface Q4 --elements 16 64 256 --kind both --json /tmp/contact-cpu.json

# 高阶面单元，GPU 显存峰值
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --device cuda --surface Q8 --elements 64 256 --json /tmp/contact-cuda.json

# 保留计算图的前向，以及前向加反向
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --surface Q8 --elements 16 64 --grad-mode forward
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --surface Q8 --elements 16 64 --grad-mode backward

# 单独测势能、只求力，或调整优化版批大小
PYTHONPATH=src python benchmarks/benchmark_contact.py --operation energy
PYTHONPATH=src python benchmarks/benchmark_contact.py --operation force --pair-batch-size 128

# 大量候选但接触未激活的合成场景
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --surface T3 --elements 256 --kind self --gap 2 --implementation all --operation energy

# 读取真实模型及其已求解构型；只评估启用的接触，不重新求解
PYTHONPATH=src python benchmarks/benchmark_contact.py \
    --model /path/to/femodel_5.npz --result /path/to/result_load_case_2_iter_5.npz \
    --implementation all --operation energy --json /tmp/contact-real.json
```

每个规模、接触类型和实现均使用独立子进程，避免旧版本释放后留下的分配器缓存影响新版本。
内存从第一次调用就开始统计；计时在首次调用和预热后取中位数，默认 3 次。
返回的 COO 输出在计时结束前保持存活。CPU 默认设置 intra-op 单线程和 inter-op 单线程。
GPU 计时前后同步设备，包含 CPU KD-tree 搜索及数据传输，而不只测异步 kernel 提交。

- `RSS peak/growth MiB`：第一次接触调用期间每 1 ms 采样的 RSS 峰值，以及相对输入就绪时的增量。
  其中包含 Python/PyTorch 运行时、原生张量、搜索临时内存和分配器缓存；不是张量精确占用。
  模型初始化不在采样范围内。采样可能漏掉短于采样周期的临时分配。
  JSON 同时保留进程整个生命周期的高水位 `peak_rss_mib`，实际接触调用的采样峰值是
  `operation_peak_rss_mib`；避免将模型初始化的高水位误认为接触开销。
  采样线程只在第一次调用时运行，不影响随后重复计时。
- `CUDA peak/extra MiB`：PyTorch allocator 峰值 allocated，及其相对输入构造后 allocated 的增量。
  JSON 另外记录峰值 reserved。该统计不包含 CUDA 驱动等由 PyTorch allocator 以外分配的空间。
- `Output MiB`：返回张量的总数据量，包含 COO 索引和值。
- `grad-mode off/forward/backward`：分别表示不建图、保留前向图、以及前向加一次反向。
  反向目标使用势能平方或残余力/切线值的平方和，并对位移和接触参数求梯度。

输入使用真实 FE 形函数和高斯积分规则，测量范围是接触计算，包含搜索，
不包含建模、材料计算和全局刚度装配。每侧单元数由 `--elements` 指定；自接触把两个面片合成同一表面。
基准使用平面面片，以避免旧自接触曲面导数错误干扰对照。
`benchmarks/_contact_legacy.py` 是优化前实现的冻结副本，仅供回归和测量。
`--implementation previous` 使用最初的内存优化流程（筛选/势能与导数共用小批次），
`optimized` 使用当前流程，`all` 同时测量最初版本、上一版和当前版。
真实模型模式读取所有启用的接触载荷，并通过保存的 result 恢复载荷条件和变形构型；
表中的面单元数是各接触载荷第一侧单元数之和。读取过程不会改写模型或结果文件。
大规模旧版本若 OOM，脚本会记录失败并继续运行其他行；这时可以仅测 `--implementation optimized`。

## 稠密接触 CPU 实测（第一次流程优化）

Intel i9-12900K，PyTorch 2.9.1+cu128，float64，单线程；每侧 64 个 Q8 面单元，
1964 个候选对，返回 COO 张量共 54.11 MiB。此会话不可用 CUDA，以下不是显存数据。

| 计算范围 | 旧版时间 | 新版时间 | 旧版 RSS 增量峰值 | 新版 RSS 增量峰值 |
| --- | ---: | ---: | ---: | ---: |
| 不建图的残余力和切线 | 884 ms | 431 ms | 1072 MiB | 158 MiB |
| 残余力和切线前向加反向 | 2544 ms | 1605 ms | 2106 MiB | 482 MiB |

RSS 包含分配器缓存，具体数值会随环境波动；GPU 的峰值应通过上述 CUDA 命令另行测量。
上表是第一次内存优化时按进程高水位测量的历史数据；当前 benchmark 改为单独采样接触调用，
因此其 RSS 数值不应与上表直接混用。

## 真实执行器模型回归

`01_extension_actuator_T20261130_151237` 的第 5 步有两个 T3 自接触面，
共 19168 个面单元。载荷条件 2 的最终构型中，初始法向排除后仍有 170913 个候选对，
但接触势能为零。这种状态下，上一版使用 256 对的小批次进行筛选和势能计算，
导致大量调度开销；合成稠密接触基准没有覆盖这个场景。

修正使用较大的有界批次筛选/计算势能，并且每次势能求值只计算一次表面几何。
二阶导数仍使用原来的小批次；接触势能、搜索规则、阈值、残余力及切线公式均未改变。

三个后期模型在各自载荷条件 2 的最终构型下，两个接触载荷合计单次势能求值：

| 模型步 | 候选对数 | 上一版流程 | 修正后 |
| --- | ---: | ---: | ---: |
| 3 | 89031 | 425 ms | 181 ms |
| 4 | 126119 | 1413 ms | 196 ms |
| 5 | 170913 | 1228 ms | 242 ms |

这些数据使用 CPU 单线程、独立进程、3 次计时中位数，包含接触搜索。
线程数不同会影响结果；第 5 步修正后在 16 线程下单次势能求值约 93 ms。

在 CPU 单线程、独立进程下，从同一第 5 步模型和载荷条件重新求解：

| 项目 | 上一版流程 | 修正后 |
| --- | ---: | ---: |
| 完整求解耗时 | 41.86 s | 14.35 s |
| 刚度装配累计 | 11.32 s | 4.17 s |
| 线搜索累计 | 20.06 s | 2.75 s |
| 牛顿迭代次数 | 5 | 5 |

两次均收敛，最终广义位移数组完全一致。上述完整求解包括材料装配和线性求解，
与 `benchmark_contact.py --model ... --result ...` 的接触单独计时范围不同。
测试还加入了大量无效候选对的场景，以及新旧势能批次组织的值和梯度一致性检查。
