# GitHub Actions 与 PyPI 发布

流程沿用 `cpgeo`：原生测试 → 源码包 → 五个平台 wheel → CUDA 版 Torch 兼容性测试 → PyPI/TestPyPI。
入口为 `.github/workflows/release.yml`，wheel 配置在 `.github/cibuildwheel.toml`。

| 平台 | Runner | Python | CPU PyTorch |
| --- | --- | --- | --- |
| Linux x86_64 | `ubuntu-24.04` | 3.12 | 2.9.1 |
| Linux ARM64 | `ubuntu-24.04-arm` | 3.12 | 2.9.1 |
| Windows x86_64 | `windows-2022` | 3.12 | 2.9.1 |
| Windows ARM64 | `windows-11-arm` | 3.12 | 2.9.1 |
| macOS Apple Silicon | `macos-15` | 3.12 | 2.9.1 |

所有平台统一使用 PyTorch 2.9.1 和 NumPy 2.x。macOS 仅构建和测试 Apple Silicon。

原生任务编译内核、C API、C++/Python 封装和示例，运行 CTest。
随后复用该构建目录检查 strict 和默认 editable 安装，确认动态库位于导入包内，
并在两种安装方式下运行完整 Python 绑定测试。
Windows/Linux x86_64 原生任务安装 MKL，并强制验证 `auto` 和显式 `pardiso`
实际选用 PARDISO，而不是仅验证回退求解成功。wheel 的独立安装测试同样验证
运行库自动发现、多右端项、float32 回退，以及显式缺失 MKL 时的诊断。
另在独立进程中交替执行 40 次 PyTorch 运算、自动微分和 PARDISO 分解求解，
关闭 OpenMP 重复加载豁免，检查默认 TBB 线程层及显式 SEQUENTIAL 配置，
覆盖 Windows 延迟触发的 OpenMP 运行库冲突。
测试直接查询 MKL 的实际线程层编号，避免仅凭诊断字符串误判 TBB/GNU。
wheel 从同一个 sdist 构建，修复依赖后在独立环境验证包内动态库加载和自动微分。
LibTorch 由 `torch` 依赖提供，不再打包一份相同运行库。wheel 使用 `py3-none-平台`
标签；这里验证 Python 3.12，PyTorch 自身仍须支持使用者的 Python 版本。

## CUDA 版 Torch 兼容性

Linux x86_64、Linux ARM64 和 Windows x86_64 额外使用 `torch==2.9.1+cu128`
测试。任务下载 CPU 构建任务产出的原始 wheel，用 `--no-index --no-deps` 安装，
检查 Torch 确为 CUDA 12.8 构建、加载的是包内动态库，然后运行完整的
`tests/python/test_bindings.py`，覆盖静力求解、自动微分、灵敏度和归档；
x86_64 还运行 `tests/python/test_pardiso.py` 验证 MKL 与 CUDA 版 Torch 共存。
此过程不重新编译 TorchFEA，验证同一份发布包可以搭配 CPU/CUDA 两种 Torch。
另用 CUDA 版 Torch 的头文件和预编译库编译、运行一个小型 C++ 程序，
指定不存在的 `nvcc` 路径并检查未启用 CUDA 编译语言，验证构建不依赖本机 CUDA Toolkit。
程序检查 CPU 运算及 CUDA 后端注册；发现可用 GPU 时还执行一次 CUDA 运算。
[官方 CUDA wheel 列表](https://download.pytorch.org/whl/cu128/torch/)

这些普通 runner 没有 GPU，验证的是 CUDA 版 Torch 的安装、加载和 CPU 执行兼容性。
绑定测试中的 GPU 运算用例在没有设备时会跳过；GPU 实算仍需有 NVIDIA GPU 的 runner。
CUDA 兼容性任务全部通过后，统一的 `CI` 检查才会成功，才允许发布 PyPI/TestPyPI。

## 触发方式

- 提交到 `main`、面向 `main` 的 PR：构建、测试，保存 artifacts，不发布。
- 手动运行 `build-only`：只构建和测试。
- 手动运行 `testpypi`：全部通过后发布 TestPyPI。
- 推送 `v<版本>` 标签：全部通过后发布 PyPI。

标签须与 `pyproject.toml` 的 `[project].version` 一致，例如 `v2.0.0`。
当前 `main` 尚无 C++ 源码，需在合入 C++ 分支后运行这套流水线。

## Trusted Publishing

与 `cpgeo` 相同，在 PyPI/TestPyPI 项目的 Publishing 中配置 GitHub publisher：

| 字段 | PyPI | TestPyPI |
| --- | --- | --- |
| Project name | `torchfea` | `torchfea` |
| Owner | `sssnnn7119` | `sssnnn7119` |
| Repository | `torchfea` | `torchfea` |
| Workflow | `release.yml` | `release.yml` |
| Environment | `pypi` | `testpypi` |

GitHub 仓库建立同名 Environment。工作流使用 `id-token: write`，不存储 PyPI token。
[PyPI 配置说明](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

## main 保护

`.github/rulesets/main.json` 要求通过 PR 合并、`CI` 成功、跟上最新主线、解决讨论，
同时禁止删除和强推。审批数设为 0，支持单人维护，无绕过名单。

先让工作流在 GitHub 运行一次，随后在 **Settings → Rules → Rulesets →
New ruleset → Import a ruleset** 导入 JSON。文件本身不会自动启用远端规则。
[GitHub 导入说明](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/managing-rulesets-for-a-repository#importing-a-ruleset)
