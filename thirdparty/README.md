# Vendored native dependencies

CMake builds these sources in the build tree. LibTorch is supplied separately for
the target platform. PARDISO uses the optional Intel MKL runtime on x86.

| Directory | Upstream version | Use |
| --- | --- | --- |
| [eigen](eigen/README.md) | Eigen 3.4.1 | Sparse matrices and the SparseLU direct solver |
| [ckdtree](ckdtree/LICENSE.txt) | SciPy 1.17.1 | Contact neighbor searches |
| [libzip](libzip/LICENSE) | libzip 1.11.4 | ZIP store and deflate for NPZ archives |
| [zlib](zlib/LICENSE) | zlib 1.3.1 | Deflate and CRC32 |

## Source archives

| Release archive | SHA-256 |
| --- | --- |
| [libzip 1.11.4](https://libzip.org/download/libzip-1.11.4.tar.xz) | `8a247f57d1e3e6f6d11413b12a6f28a9d388de110adc0ec608d893180ed7097b` |
| [zlib 1.3.1](https://zlib.net/fossils/zlib-1.3.1.tar.gz) | `9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23` |

The libzip integration uses the upstream platform checks and links the
vendored zlib target. The zlib target uses the upstream portable C sources and
configuration header. Each directory retains its upstream license.

- `gmsh/gmshc.h` is the unmodified Gmsh 4.15.2 C API header from the
  [Gmsh SDK](https://gmsh.info/). See `gmsh/LICENSE.txt`. The runtime library is external.
- `nlohmann/json.hpp` is the [3.12.0 single header](https://github.com/nlohmann/json/releases/tag/v3.12.0)
  for CAD history files. See `nlohmann/LICENSE.MIT`.
