# TorchFEA command-line solver

**English** · [简体中文](README.zh-CN.md)

The solver reads a single `.tfea` file. Its `definition` section stores the assembly definition. The `solver` section stores solver options, the full step tree and all load parameters for each step. The solver writes one `.tres` archive per converged step and optionally exports ParaView grids.

The CLI produces a single executable. Provide the matching LibTorch shared libraries through an external SDK or PyTorch installation. MKL is optional. See [Build and runtime configuration](BUILD.md) for details.

## Two-step cantilever beam analysis

After building in `build/native`, run these commands from the repository root on Linux or macOS.

The filename is `torchfea-<version>-<platform>-<architecture>-torch<LibTorch version>`, with an additional `.exe` on Windows. The examples use x86-64 and LibTorch 2.9.1. Set `solver` to the path of your build.

```sh
solver=build/native/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --info
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o build/example/beam --export vtu
```

On Windows with Visual Studio, add the LibTorch DLL directory to `PATH` and run these commands in PowerShell.

```powershell
$solver = ".\build\native\bin\Release\torchfea-2.0.1-windows-x86_64-torch2.9.1.exe"
& $solver example\models\beam.tfea --info
& $solver example\models\beam.tfea --check
& $solver example\models\beam.tfea -o build\example\beam --export vtu
```

The [beam model](../../../example/models/beam.tfea) has ten C3D8 elements, 44 nodes and two load steps. The `bend` step starts from the equilibrium of `preload`. Check that both report `converged` in `build/example/beam/summary.json`. Open `build/example/beam/bend.vtu` in ParaView and apply **Warp By Vector** using `Displacement`. The minimum Z displacement is about `−0.004640` in model units. Increase the display scale to make the deformation visible.

Use `--version` to see the build-time LibTorch version. Use the same version, CPU or CUDA build, and C++ ABI on the target system. If the executable cannot start, put the matching library directory on `LD_LIBRARY_PATH` (Linux), `DYLD_LIBRARY_PATH` (macOS), or `PATH` (Windows).

## Options

```text
<executable> MODEL.tfea [options]
<executable> --convert INPUT OUTPUT
```

| Option                                | Behavior                                                                                                                                                             |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--convert old.npz new.tfea`          | Convert a [legacy model](../../../modules/compat/README.md) into `new.tfea` with its load parameters. This feature uses `TORCHFEA_ENABLE_COMPAT`, enabled by default |
| `--info`                              | Show stored mesh counts before order promotion, solver settings, and each load step with its parent                                                                  |
| `--check`                             | Prepare the mesh and degrees of freedom on CPU, then apply each target load                                                                                          |
| `-d, --devices cpu cpu cuda:0 cuda:0` | Override the saved worker list. Each entry is one solver worker. CUDA requires a CUDA-enabled build and a working GPU                                                |
| `--device cpu`                        | Use one CPU worker, including when the saved model requests CUDA                                                                                                     |
| `-o, --output DIR`                    | Write to DIR. By default, `path/model.tfea` writes to `path/model/`. Choose a fresh directory for a new run                                                          |
| `--log FILE`                          | Append diagnostics to FILE. The default is `model.log` inside the output directory                                                                                   |
| `--export vtu`                        | Write one unstructured grid for each converged step                                                                                                                  |
| `--verbose` / `--quiet`               | Show detailed records or suppress normal progress. Library warnings and errors may still appear on stderr                                                            |
| `-h, --help` / `--version`            | Print usage or version                                                                                                                                               |

Load dependencies follow the archived step tree even with several workers. Workers are independent of the number of CPU threads used inside tensor operations. If the saved worker list requests an unavailable device, specify `--device cpu`. On x86 the solver searches the active Conda environment for MKL. You can also set `PYPARDISO_MKL_RT` to the runtime library path. If MKL is unavailable, the direct solver uses Eigen SparseLU.

## Reading results

-   `summary.json` records the input model path, solver version, solve time in seconds and the ordered step list. Each entry contains `name`, `parent`, `converged` and `status`. Status values are `converged`, `not_converged` and `skipped`. Converged steps also include the device, backend and relative output filenames. Use these filenames directly. Nonportable names and collisions receive a unique fallback such as `step-2.tres`.
-   Each `.tres` stores the model hash, target loads, equilibrium displacement, backend and device. Only converged steps produce a `.tres` archive and an optional `.vtu` grid.
-   `.vtu` contains the reference mesh of each placed solid instance and nodal `Displacement`. Cell arrays `FirstPiolaStress` and `GreenLagrangeStrain` contain nine row-major components in global axes, averaged using reference quadrature volumes.
-   `.log` includes iteration details. Parallel runs label tasks with the worker and device.

| Exit | Meaning                                                                                          |
| ---- | ------------------------------------------------------------------------------------------------ |
| 0    | Requested operation succeeded. For a solve, every step converged                                 |
| 1    | Input file, device or solver error                                                               |
| 2    | Command-line error or unknown model or load type                                                 |
| 3    | At least one step failed to converge or was skipped. Inspect `summary.json` before using results |
| 4    | Output path conflict or write failure. Some files may already exist                              |

`converged` is true when the step reaches equilibrium at its target load. If a parent fails to converge, the scheduler skips its descendants and continues independent branches. For automation, check the process exit code before opening any existing summary.
