# Vendored native dependencies

CMake builds these sources in the build tree. LibTorch is supplied separately for
the target platform. PARDISO uses the optional Intel MKL runtime on x86.

| Directory | Upstream version | Use |
| --- | --- | --- |
| [eigen](eigen/README.md) | Eigen 3.4.1 | Sparse matrix interface |
| [ckdtree](ckdtree/LICENSE.txt) | SciPy 1.17.1 | Contact neighbor searches |
| [superlu](superlu/License.txt) | SuperLU 7.0.1 | Sparse direct solver with its upstream CBLAS implementation |
| [libzip](libzip/LICENSE) | libzip 1.11.4 | ZIP store and deflate for NPZ archives |
| [zlib](zlib/LICENSE) | zlib 1.3.1 | Deflate and CRC32 |

## Source archives

| Release archive | SHA-256 |
| --- | --- |
| [SuperLU 7.0.1](https://codeload.github.com/xiaoyeli/superlu/tar.gz/refs/tags/v7.0.1) | `86dcca1e086f8b8079990d07f00eb707fc9ef412cf3b2ce808b37956f0de2cb8` |
| [libzip 1.11.4](https://libzip.org/download/libzip-1.11.4.tar.xz) | `8a247f57d1e3e6f6d11413b12a6f28a9d388de110adc0ec608d893180ed7097b` |
| [zlib 1.3.1](https://zlib.net/fossils/zlib-1.3.1.tar.gz) | `9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23` |

The SuperLU integration uses the upstream SRC and CBLAS source lists with a
build-tree configuration header, 32-bit sparse indices, and all four scalar
types. The libzip integration uses the upstream platform checks and links the
vendored zlib target. The zlib target uses the upstream portable C sources and
configuration header. Each directory retains its upstream license.
