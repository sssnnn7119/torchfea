# TorchFEA command-line solver

**English** · [简体中文](README.zh-CN.md)

Run a static analysis from a `.tfea` model, save a `.tres` archive per load step, and optionally export ParaView grids. The CLI produces a single executable. Provide the matching LibTorch shared libraries through an external SDK or PyTorch installation. MKL is optional. See [Build and runtime configuration](BUILD.md) for details.

## Try the two-step beam

After building in `build/native`, run these commands from the repository root on Linux or macOS.

The filename is `torchfea-<version>-<platform>-<architecture>-torch<LibTorch version>`, with an additional `.exe` on Windows. The examples use x86-64 and LibTorch 2.9.1. Set `solver` to the path of your build.

```sh
solver=build/native/bin/torchfea-2.0.0-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --info
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o results --export vtu
```

On Windows with Visual Studio, add the LibTorch DLL directory to `PATH` and run these commands in PowerShell.

```powershell
$solver = ".\build\native\bin\Release\torchfea-2.0.0-windows-x86_64-torch2.9.1.exe"
& $solver example\models\beam.tfea --info
& $solver example\models\beam.tfea --check
& $solver example\models\beam.tfea -o results --export vtu
```

The model has ten C3D8 elements and 44 nodes. The `bend` step starts from the equilibrium of `preload`. Check that both report `converged` in `results/summary.json`. Open `results/bend.vtu` in ParaView and apply **Warp By Vector** using `Displacement`. The minimum Z displacement is about `−0.004640` in model units. Increase the display scale to make the deformation visible.

Use `--version` to see the build-time LibTorch version. Use the same version, CPU or CUDA build, and C++ ABI on the target system. If the executable cannot start, put the matching library directory on `LD_LIBRARY_PATH` (Linux), `DYLD_LIBRARY_PATH` (macOS), or `PATH` (Windows).

## Options

```text
<executable> MODEL.tfea [options]
<executable> --convert INPUT OUTPUT
```

| Option                                | Behavior                                                                                                                                     |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `--convert old.npz new.tfea`          | Convert a legacy Python or C++ NPZ model to a new model file and exit without solving. Requires `TORCHFEA_ENABLE_COMPAT`, enabled by default |
| `--info`                              | Show stored mesh counts before order promotion, step parents and solver settings. No device allocation or solve                              |
| `--check`                             | Prepare the mesh and degrees of freedom on CPU, then apply each target load. This check skips solver iterations and convergence testing      |
| `-d, --devices cpu cpu cuda:0 cuda:0` | Override the saved worker list. Each entry is one solver worker. CUDA requires a CUDA-enabled build and a working GPU                        |
| `--device cpu`                        | Use one CPU worker, including when the saved model requests CUDA                                                                             |
| `-o, --output DIR`                    | Write to DIR. By default, `path/model.tfea` writes to `path/model/`. Choose a fresh directory for a new run                                  |
| `--log FILE`                          | Append diagnostics to FILE. The default is `model.log` inside the output directory                                                           |
| `--export vtu`                        | Write one unstructured grid for each step with an accepted state                                                                             |
| `--verbose` / `--quiet`               | Show detailed records or suppress normal progress. Library warnings and errors may still appear on stderr                                    |
| `-h, --help` / `--version`            | Print usage or version                                                                                                                       |

Load dependencies follow the archived step tree even with several workers. Workers are independent of the number of CPU threads used inside tensor operations. If the saved worker list requests an unavailable device, specify `--device cpu`. On x86 the solver searches the active Conda environment for MKL. You can also set `PYPARDISO_MKL_RT` to the runtime library path. If MKL is unavailable, the direct solver uses Eigen SparseLU.

## Reading results

-   `summary.json` records the input path, solver version, solve time in seconds and the ordered step list. Each entry gives the original name, parent, status, load factor, device, backend and relative output filenames. Use these filenames directly. Nonportable names and collisions receive a unique fallback such as `step-2.tres`.
-   `.tres` stores the target loads, last accepted generalized coordinates and convergence information for one step. Keep the matching `.tfea` for reconstruction. A skipped step has no coordinates.
-   `.vtu` contains the reference mesh of each placed solid instance and nodal `Displacement`. Cell arrays `FirstPiolaStress` and `GreenLagrangeStrain` contain nine row-major components in global axes, averaged using reference quadrature volumes. An incomplete step shows its last accepted state. A skipped step has no grid.
-   `.log` includes iteration details. Parallel runs label tasks with the worker and device.

| Exit | Meaning                                                                                  |
| ---- | ---------------------------------------------------------------------------------------- |
| 0    | Requested operation succeeded. For a solve, every step converged                         |
| 1    | Model, device or solver error                                                            |
| 2    | Invalid command line                                                                     |
| 3    | At least one step was incomplete or skipped. Inspect `summary.json` before using results |
| 4    | Output path conflict or write failure. Some files may already exist                      |

A returned load factor is the fraction of the increment from the parent to the current target. An incomplete parent prevents its children from running. Independent branches can still finish. For automation, check the process exit code before opening any existing summary.
