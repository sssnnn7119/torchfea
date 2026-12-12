#include "solver/sparse_solver.h"

#include "logging.h"

#include <Eigen/SparseLU>

#include <algorithm>
#include <array>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#define TORCHFEA_X86_PARDISO
#endif

#if defined(TORCHFEA_X86_PARDISO) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(TORCHFEA_X86_PARDISO)
#include <dlfcn.h>
#endif

namespace torchfea
{
    namespace
    {
        /// Builds canonical CSR for validated real CPU entries, retaining explicit zeros.
        template <typename Scalar>
        torch::Tensor cpu_csr_from_coo(const torch::Tensor &p_indices,
                                       const torch::Tensor &p_values,
                                       const int64_t p_size)
        {
            const auto indices = p_indices.resolve_neg().contiguous();
            const auto values = p_values.resolve_neg().contiguous();
            const auto nnz = values.numel();
            // from_coo has checked both dtypes. The non-template accessor also avoids
            // differences in const_data_ptr<T> symbol mangling between Clang and LibTorch.
            const auto rows = static_cast<const int64_t *>(indices.const_data_ptr());
            const auto cols = rows + nnz;
            const auto data = static_cast<const Scalar *>(values.const_data_ptr());

            // Group input positions by row, preserving the addition order of duplicate entries.
            std::vector<int> offsets(p_size + 1, 0);
            for (int i = 0; i < nnz; ++i)
            {
                ++offsets[rows[i] + 1];
            }
            std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
            auto next = offsets;
            const auto positions = std::make_unique_for_overwrite<int[]>(nnz);
            for (int i = 0; i < nnz; ++i)
            {
                positions[next[rows[i]]++] = i;
            }

            const auto crow = torch::empty({p_size + 1}, indices.options());
            const auto col = torch::empty({nnz}, indices.options());
            const auto coefficients = torch::empty_like(values);
            const auto row_ptr = crow.mutable_data_ptr<int64_t>();
            const auto col_ptr = col.mutable_data_ptr<int64_t>();
            const auto value_ptr = coefficients.mutable_data_ptr<Scalar>();
            std::vector<int> last_row(p_size, -1);
            std::vector<Scalar> sums(p_size);
            int count = 0;
            row_ptr[0] = 0;
            for (int row = 0; row < p_size; ++row)
            {
                const int start = count;
                for (int j = offsets[row]; j < offsets[row + 1]; ++j)
                {
                    const int i = positions[j];
                    const auto column = cols[i];
                    if (last_row[column] != row)
                    {
                        last_row[column] = row;
                        col_ptr[count++] = column;
                        sums[column] = data[i];
                    }
                    else
                    {
                        sums[column] += data[i];
                    }
                }
                std::sort(col_ptr + start, col_ptr + count);
                for (int j = start; j < count; ++j)
                {
                    value_ptr[j] = sums[col_ptr[j]];
                }
                row_ptr[row + 1] = count;
            }
            return torch::sparse_csr_tensor(crow,
                                            col.narrow(0, 0, count),
                                            coefficients.narrow(0, 0, count),
                                            {p_size, p_size},
                                            values.options().layout(at::kSparseCsr));
        }

        /// Selects the factorization precision using the Python backend's dtype promotion rules.
        at::ScalarType sparse_lu_dtype(at::ScalarType p_dtype)
        {
            switch (p_dtype)
            {
                case at::kBool:
                case at::kByte:
                case at::kChar:
                case at::kShort:
                case at::kHalf:
                case at::kFloat:
                    return at::kFloat;
                case at::kInt:
                case at::kLong:
                case at::kDouble:
                    return at::kDouble;
                case at::kComplexFloat:
                case at::kComplexDouble:
                    return p_dtype;
                default:
                    throw std::invalid_argument("Unsupported SparseLU matrix dtype");
            }
        }

        /// Checks narrowing before handing CSR indices to the 32-bit solver ABI.
        void check_index_range(const torch::Tensor &p_matrix)
        {
            constexpr auto max_index = std::numeric_limits<int>::max();
            if (p_matrix.size(0) >= max_index || p_matrix._nnz() >= max_index)
            {
                throw std::overflow_error("Sparse matrix exceeds the direct solver index range");
            }
        }

#ifdef TORCHFEA_X86_PARDISO
        // PyPardiso calls MKL's LP64 ABI with 32-bit indices and 64 pointer slots.
        using PardisoCall = void (*)(void *,
                                     const int *,
                                     const int *,
                                     const int *,
                                     const int *,
                                     const int *,
                                     const void *,
                                     const int *,
                                     const int *,
                                     int *,
                                     const int *,
                                     int *,
                                     const int *,
                                     void *,
                                     void *,
                                     int *);

        /// Reads native environment paths without narrowing Windows Unicode names.
        std::optional<std::filesystem::path> environment_path(const char *p_name)
        {
#ifdef _WIN32
            const std::string name(p_name);
            const std::wstring wide_name(name.begin(), name.end());
            const auto value = _wgetenv(wide_name.c_str());
#else
            const auto value = std::getenv(p_name);
#endif
            if (value && *value)
            {
                return std::filesystem::path(value);
            }
            return {};
        }

        /// Loads MKL on demand, retaining its dependency directory for delayed DLL loads.
        class PardisoRuntime
        {
        public:
            PardisoCall m_call = nullptr;   ///< MKL's LP64 PARDISO entry point.
            std::string m_error;            ///< Loader or missing-symbol diagnostic.
            std::string m_threading_layer;  ///< Selected SDL threading layer.

            explicit PardisoRuntime(const std::filesystem::path &p_path)
            {
#ifdef _WIN32
                DWORD flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
                if (p_path.is_absolute())
                {
                    flags |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
                    this->m_directory = AddDllDirectory(p_path.parent_path().c_str());
                }
                this->m_library = LoadLibraryExW(p_path.c_str(), nullptr, flags);
                if (this->m_library)
                {
                    this->m_call = reinterpret_cast<PardisoCall>(GetProcAddress(this->m_library, "pardiso"));
                }
                if (!this->m_call)
                {
                    this->m_error = "WinError " + std::to_string(GetLastError());
                }
#else
                this->m_library = dlopen(p_path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (this->m_library)
                {
                    this->m_call = reinterpret_cast<PardisoCall>(dlsym(this->m_library, "pardiso"));
                }
                if (!this->m_call)
                {
                    const auto error = dlerror();
                    this->m_error = error ? error : "Missing pardiso symbol";
                }
#endif
                if (this->m_call)
                {
                    this->configure_threading();
#ifdef __linux__
                    // pip installs TBB beside MKL, outside the system loader's search path.
                    // Resolve it before MKL's first solve, which would abort on a missing TBB.
                    if (this->m_threading_layer == "TBB")
                    {
                        constexpr auto name = "libtbb.so.12";
                        if (p_path.is_absolute())
                        {
                            this->m_tbb = dlopen((p_path.parent_path() / name).c_str(), RTLD_NOW | RTLD_LOCAL);
                        }
                        if (!this->m_tbb)
                        {
                            this->m_tbb = dlopen(name, RTLD_NOW | RTLD_LOCAL);
                        }
                        if (!this->m_tbb)
                        {
                            this->m_call = nullptr;
                            this->m_error = dlerror();
                        }
                    }
#endif
                }
            }

            PardisoRuntime(const PardisoRuntime &) = delete;
            PardisoRuntime &operator=(const PardisoRuntime &) = delete;

            ~PardisoRuntime()
            {
                if (this->m_library)
                {
#ifdef _WIN32
                    FreeLibrary(this->m_library);
#else
                    dlclose(this->m_library);
#endif
                }
#ifdef _WIN32
                if (this->m_directory)
                {
                    RemoveDllDirectory(this->m_directory);
                }
#elif defined(__linux__)
                if (this->m_tbb)
                {
                    dlclose(this->m_tbb);
                }
#endif
            }

        private:
#ifdef _WIN32
            HMODULE m_library = nullptr;  ///< Owned native module reference.
            DLL_DIRECTORY_COOKIE m_directory =
                nullptr;  ///< Dependency path retained for the module lifetime.
#else
            void *m_library = nullptr;  ///< Owned native module reference.
#ifdef __linux__
            void *m_tbb = nullptr;  ///< Keep the adjacent TBB runtime loaded until MKL is released.
#endif
#endif

            /// Selects parallel TBB before the first MKL call, preserving an explicit user choice.
            void configure_threading()
            {
                if (const auto layer = std::getenv("MKL_THREADING_LAYER"); layer && *layer)
                {
                    this->m_threading_layer = layer;
                    return;
                }
                // MKL_THREADING_TBB from the public SDL ABI; no MKL SDK is needed to build.
                constexpr int tbb_threading = 4;
                using SetThreadingLayer = int (*)(int);
#ifdef _WIN32
                const auto set_layer = reinterpret_cast<SetThreadingLayer>(
                    GetProcAddress(this->m_library, "MKL_Set_Threading_Layer"));
#else
                const auto set_layer =
                    reinterpret_cast<SetThreadingLayer>(dlsym(this->m_library, "MKL_Set_Threading_Layer"));
#endif
                if (!set_layer)
                {
                    this->m_call = nullptr;
                    this->m_error = "MKL runtime is missing MKL_Set_Threading_Layer";
                    return;
                }
                const int selected = set_layer(tbb_threading);
                if (selected != tbb_threading)
                {
                    this->m_call = nullptr;
                    this->m_error =
                        "MKL cannot select TBB threading (current layer: " + std::to_string(selected) +
                        "). Set MKL_THREADING_LAYER before starting the process.";
                    return;
                }
                this->m_threading_layer = "TBB";
            }
        };

        /// Cached runtime and the exact paths tried during its first lookup.
        struct PardisoLookup
        {
            std::shared_ptr<const PardisoRuntime> m_runtime;  ///< Loaded MKL SDL, if available.
            std::string m_diagnostic;                         ///< Successful path or loader errors.
        };

        const PardisoLookup &pardiso_runtime()
        {
            static const auto lookup = []
            {
#ifdef _WIN32
                constexpr std::array names{"mkl_rt.dll", "mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.1.dll"};
#elif defined(__APPLE__)
                constexpr std::array names{"libmkl_rt.dylib"};
#else
                constexpr std::array names{
                    "libmkl_rt.so", "libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so.1"};
#endif
                std::vector<std::filesystem::path> candidates;
                if (const auto explicit_path = environment_path("PYPARDISO_MKL_RT"))
                {
                    candidates.push_back(*explicit_path);
                }
                else
                {
                    for (const auto variable : {"VIRTUAL_ENV", "CONDA_PREFIX", "MKLROOT"})
                    {
                        if (const auto prefix = environment_path(variable); prefix && prefix->is_absolute())
                        {
#ifdef _WIN32
                            const std::array directories{
                                *prefix / "Library" / "bin", *prefix / "bin", *prefix / "redist" / "intel64"};
#else
                            const std::array directories{*prefix / "lib", *prefix / "lib" / "intel64"};
#endif
                            for (const auto &directory : directories)
                            {
                                for (const auto name : names)
                                {
                                    candidates.push_back(directory / name);
                                }
                            }
                        }
                    }
                    for (const auto name : names)
                    {
                        candidates.emplace_back(name);
                    }
#ifdef _WIN32
                    // Native applications may install MKL through PATH without a Python/Conda prefix.
                    if (const auto search_path = environment_path("PATH"))
                    {
                        const auto &value = search_path->native();
                        size_t offset = 0;
                        while (offset <= value.size())
                        {
                            const auto end = value.find(L';', offset);
                            auto entry = value.substr(offset, end == std::wstring::npos ? end : end - offset);
                            if (entry.size() >= 2 && entry.front() == L'"' && entry.back() == L'"')
                            {
                                entry = entry.substr(1, entry.size() - 2);
                            }
                            const std::filesystem::path directory(entry);
                            if (directory.is_absolute())
                            {
                                for (const auto name : names)
                                {
                                    candidates.push_back(directory / name);
                                }
                            }
                            if (end == std::wstring::npos)
                            {
                                break;
                            }
                            offset = end + 1;
                        }
                    }
#endif
                }
                PardisoLookup result;
                for (const auto &path : candidates)
                {
                    const auto encoded = path.u8string();
                    const std::string name(encoded.begin(), encoded.end());
                    auto library = std::make_shared<PardisoRuntime>(path);
                    if (library->m_call)
                    {
                        result.m_runtime = std::move(library);
                        result.m_diagnostic = "Loaded MKL PARDISO: " + name +
                                              " (threading=" + result.m_runtime->m_threading_layer + ")";
                        return result;
                    }
                    result.m_diagnostic += "\n  " + name + ": " + library->m_error;
                }
                result.m_diagnostic =
                    "MKL PARDISO runtime unavailable. Install mkl in the active environment "
                    "or set PYPARDISO_MKL_RT to the full runtime library path before loading TorchFEA. "
                    "Tried:" +
                    result.m_diagnostic;
                return result;
            }();
            return lookup;
        }
#endif
    }  // namespace

    class SparseSolver::DirectFactors
    {
    public:
        virtual ~DirectFactors() = default;

        virtual void factorize(const torch::Tensor &p_matrix) = 0;

        virtual torch::Tensor solve(const torch::Tensor &p_rhs) = 0;
    };

    template <class Scalar>
    class SparseSolver::SparseLU final : public DirectFactors
    {
    public:
        void factorize(const torch::Tensor &p_matrix) override
        {
            check_index_range(p_matrix);
            const auto rows = p_matrix.crow_indices().to(at::kInt).contiguous();
            const auto cols = p_matrix.col_indices().to(at::kInt).contiguous();
            const auto values = p_matrix.values().to(sparse_lu_dtype(p_matrix.scalar_type())).contiguous();
            using RowMatrix = Eigen::SparseMatrix<Scalar, Eigen::RowMajor>;
            const Eigen::Map<const RowMatrix> csr(p_matrix.size(0),
                                                  p_matrix.size(1),
                                                  values.numel(),
                                                  rows.data_ptr<int>(),
                                                  cols.data_ptr<int>(),
                                                  static_cast<const Scalar *>(values.const_data_ptr()));
            if (csr.rows() == 0)
            {
                return;
            }
            if (csr.nonZeros() == 0)
            {
                throw std::runtime_error("SparseLU factorization failed: singular matrix");
            }
            this->m_factors.compute(Eigen::SparseMatrix<Scalar>(csr));
            if (this->m_factors.info() != Eigen::Success)
            {
                throw std::runtime_error("SparseLU factorization failed: " +
                                         this->m_factors.lastErrorMessage());
            }
        }

        torch::Tensor solve(const torch::Tensor &p_rhs) override
        {
            using TorchScalar =
                std::conditional_t<std::is_same_v<Scalar, std::complex<float>>,
                                   c10::complex<float>,
                                   std::conditional_t<std::is_same_v<Scalar, std::complex<double>>,
                                                      c10::complex<double>,
                                                      Scalar>>;
            constexpr auto dtype = c10::CppTypeToScalarType<TorchScalar>::value;
            if (!c10::canCast(p_rhs.scalar_type(), dtype) ||
                ((dtype == at::kFloat || dtype == at::kComplexFloat) &&
                 (p_rhs.scalar_type() == at::kDouble || p_rhs.scalar_type() == at::kComplexDouble ||
                  p_rhs.scalar_type() == at::kLong || p_rhs.scalar_type() == at::kInt)))
            {
                throw std::invalid_argument(
                    "Right-hand side cannot be represented in the factorization dtype");
            }
            const auto array = p_rhs.reshape({p_rhs.size(0), -1}).to(dtype).t().contiguous();
            auto solution = torch::empty_like(array);
            using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
            const Eigen::Map<const Dense> rhs(
                static_cast<const Scalar *>(array.const_data_ptr()), array.size(1), array.size(0));
            Eigen::Map<Dense> result(
                static_cast<Scalar *>(solution.mutable_data_ptr()), array.size(1), array.size(0));
            result = this->m_factors.solve(rhs);
            if (this->m_factors.info() != Eigen::Success)
            {
                throw std::runtime_error("SparseLU solve failed");
            }
            return solution.t().reshape(p_rhs.sizes()).contiguous();
        }

    private:
        Eigen::SparseLU<Eigen::SparseMatrix<Scalar>> m_factors;
    };

#ifdef TORCHFEA_X86_PARDISO
    class SparseSolver::Pardiso final : public DirectFactors
    {
    public:
        explicit Pardiso(std::shared_ptr<const PardisoRuntime> p_runtime) : m_runtime(std::move(p_runtime))
        {
        }

        ~Pardiso() override
        {
            if (this->m_started)
            {
                this->call(-1, 1, nullptr, nullptr);
            }
        }

        void factorize(const torch::Tensor &p_matrix) override
        {
            check_index_range(p_matrix);
            this->m_n = static_cast<int>(p_matrix.size(0));
            this->m_a = p_matrix.values().contiguous();
            this->m_ia = p_matrix.crow_indices().to(at::kInt) + 1;
            this->m_ja = p_matrix.col_indices().to(at::kInt) + 1;
            if (!this->m_n || (this->m_ia.diff() == 0).any().item<bool>())
            {
                throw std::runtime_error("PARDISO requires a matrix with nonempty rows");
            }
            auto b = torch::zeros({this->m_n}, this->m_a.options());
            auto x = torch::zeros_like(b);
            this->m_started = true;
            const int error = this->call(12, 1, b.data_ptr(), x.data_ptr());
            if (error)
            {
                throw std::runtime_error("PARDISO factorization error " + std::to_string(error));
            }
        }

        torch::Tensor solve(const torch::Tensor &p_rhs) override
        {
            if (p_rhs.is_complex())
            {
                throw std::invalid_argument("PARDISO requires a real right-hand side");
            }
            const auto b = p_rhs.reshape({this->m_n, -1}).to(at::kDouble).t().contiguous();
            auto x = torch::zeros_like(b);
            TORCH_CHECK(b.size(0) <= std::numeric_limits<int>::max(), "Too many right-hand sides");
            const int error = this->call(33, static_cast<int>(b.size(0)), b.data_ptr(), x.data_ptr());
            if (error)
            {
                throw std::runtime_error("PARDISO solve error " + std::to_string(error));
            }
            return x.t().reshape(p_rhs.sizes()).contiguous();
        }

    private:
        std::shared_ptr<const PardisoRuntime> m_runtime;
        std::array<void *, 64> m_pt{};
        std::array<int, 64> m_iparm{};
        int m_n = 0;
        torch::Tensor m_a;
        torch::Tensor m_ia;
        torch::Tensor m_ja;
        bool m_started = false;

        /// Invokes the same real nonsymmetric PARDISO phases used by PyPardiso.
        int call(int p_phase, int p_nrhs, void *p_b, void *p_x) noexcept
        {
            const int one = 1;
            const int mtype = 11;
            const int msglvl = 0;
            int perm = 0;
            int error = 0;
            this->m_runtime->m_call(this->m_pt.data(),
                                    &one,
                                    &one,
                                    &mtype,
                                    &p_phase,
                                    &this->m_n,
                                    this->m_a.data_ptr(),
                                    this->m_ia.data_ptr<int>(),
                                    this->m_ja.data_ptr<int>(),
                                    &perm,
                                    &p_nrhs,
                                    this->m_iparm.data(),
                                    &msglvl,
                                    p_b,
                                    p_x,
                                    &error);
            return error;
        }
    };
#endif

    SparseSolver::SparseSolver(torch::Tensor p_matrix, const std::string &p_backend)
    {
        if (p_backend != "auto" && p_backend != "pardiso" && p_backend != "scipy" && p_backend != "cg")
        {
            throw std::invalid_argument("Unknown sparse solver backend: " + p_backend);
        }
        if (p_matrix.dim() != 2 || p_matrix.size(0) != p_matrix.size(1))
        {
            throw std::invalid_argument("SparseSolver requires a square matrix");
        }
        if (p_matrix.layout() != at::kSparse && p_matrix.layout() != at::kSparseCsr)
        {
            throw std::invalid_argument("Expected a sparse COO or CSR tensor");
        }
        // CG keeps the CSR matrix on the assembly device. Direct factors live on the CPU.
        const auto matrix = p_matrix.detach().to_sparse_csr();
        this->m_matrix = p_backend == "cg" ? matrix : matrix.cpu();
        if (p_backend == "cg")
        {
            this->m_backend = Backend::cg;
        }
        else if (p_backend == "scipy")
        {
            this->m_backend = Backend::scipy;
        }
        else if (p_backend == "pardiso")
        {
            this->m_backend = Backend::pardiso;
        }
        else
        {
            this->m_backend = Backend::automatic;
        }
    }

    SparseSolver::~SparseSolver() = default;

    std::string SparseSolver::get_backend() const
    {
        const std::lock_guard lock(this->m_lock);
        if (this->m_pardiso)
        {
            return "pardiso";
        }
        if (this->m_sparse_lu)
        {
            return "sparselu";
        }
        switch (this->m_backend.load())
        {
            case Backend::automatic:
                return "auto";
            case Backend::pardiso:
                return "pardiso";
            case Backend::scipy:
                return "sparselu";
            case Backend::cg:
                return "cg";
        }
        throw std::logic_error("Invalid sparse solver backend.");
    }

    SparseSolver SparseSolver::from_coo(const torch::Tensor &p_indices,
                                        const torch::Tensor &p_values,
                                        int64_t p_size,
                                        const std::string &p_backend)
    {
        torch::Tensor matrix;
        if (p_backend == "cg")
        {
            at::_validate_sparse_coo_tensor_args(p_indices, p_values, {p_size, p_size});
            matrix = torch::sparse_coo_tensor(
                p_indices, p_values.detach(), {p_size, p_size}, p_values.options().layout(at::kSparse));
        }
        else
        {
            if (p_indices.dim() != 2 || p_indices.size(0) != 2)
            {
                throw std::invalid_argument("Expected two rows of COO indices");
            }
            const auto indices = p_indices.detach().cpu();
            const auto values = p_values.detach().cpu();
            TORCH_CHECK(p_size >= 0, "Sparse matrix size must be nonnegative");
            TORCH_CHECK(values.dim() != 1 || indices.size(1) == values.numel(),
                        "Expected one coefficient per COO coordinate");
            at::_validate_sparse_coo_tensor_args(indices, values, {p_size, p_size});
            constexpr auto max_index = std::numeric_limits<int>::max();
            if (indices.scalar_type() == at::kLong && values.dim() == 1 && values.numel() > 0 &&
                values.numel() < max_index && p_size < max_index &&
                (values.scalar_type() == at::kFloat || values.scalar_type() == at::kDouble))
            {
                matrix = values.scalar_type() == at::kDouble
                             ? cpu_csr_from_coo<double>(indices, values, p_size)
                             : cpu_csr_from_coo<float>(indices, values, p_size);
            }
            else
            {
                matrix = torch::sparse_coo_tensor(
                             indices, values, {p_size, p_size}, values.options().layout(at::kSparse))
                             .to_sparse_csr();
            }
        }
        return SparseSolver(matrix, p_backend);
    }

    std::string SparseSolver::pardiso_diagnostic()
    {
#ifdef TORCHFEA_X86_PARDISO
        return pardiso_runtime().m_diagnostic;
#else
        return "MKL PARDISO is unavailable on this processor architecture; use Eigen::SparseLU.";
#endif
    }

    void SparseSolver::factorize()
    {
        if (this->m_backend != Backend::cg)
        {
            const std::lock_guard lock(this->m_lock);
            this->_factorize();
        }
    }

    torch::Tensor SparseSolver::solve(const torch::Tensor &p_rhs,
                                      const torch::Tensor &p_x0,
                                      double p_tol,
                                      int64_t p_max_iter)
    {
        if ((p_rhs.dim() != 1 && p_rhs.dim() != 2) || p_rhs.size(0) != this->m_matrix.size(0))
        {
            throw std::invalid_argument("Right-hand side dimensions do not match the matrix");
        }
        if (this->m_backend == Backend::cg)
        {
            return this->_solve_cg(p_rhs, p_x0, p_tol, p_max_iter);
        }
        const auto array = p_rhs.detach().cpu();
        torch::Tensor solution;
        if (array.numel())
        {
            const std::lock_guard lock(this->m_lock);
            solution = this->_solve_array(array);
        }
        else
        {
            solution = torch::empty(array.sizes(), array.options().dtype(this->m_matrix.scalar_type()));
        }
        const auto result = solution.to(p_rhs.device());
        if (result.is_floating_point() && p_rhs.is_floating_point())
        {
            return result.to(p_rhs.scalar_type());
        }
        return result;
    }

    void SparseSolver::_factorize()
    {
        if (this->m_pardiso || this->m_sparse_lu)
        {
            return;
        }
        if (this->m_backend != Backend::scipy)
        {
#ifdef TORCHFEA_X86_PARDISO
            const auto factory =
                this->m_matrix.scalar_type() == at::kDouble ? pardiso_runtime().m_runtime : nullptr;
            if (factory)
            {
                try
                {
                    this->m_pardiso = std::make_unique<Pardiso>(factory);
                    this->m_pardiso->factorize(this->m_matrix);
                    return;
                }
                catch (const std::exception &error)
                {
                    this->_handle_pardiso_failure(error);
                }
            }
            else
#endif
                if (this->m_backend == Backend::pardiso)
            {
                throw std::runtime_error(
                    "PARDISO requires a working runtime and a float64 matrix (matrix dtype: " +
                    std::string(c10::toString(this->m_matrix.scalar_type())) + "). " +
                    SparseSolver::pardiso_diagnostic());
            }
#ifdef TORCHFEA_X86_PARDISO
            else if (this->m_matrix.scalar_type() == at::kDouble && !pardiso_runtime().m_runtime)
            {
                TORCH_WARN_ONCE("Using Eigen SparseLU instead of PARDISO. ",
                                SparseSolver::pardiso_diagnostic());
            }
#endif
        }
        std::unique_ptr<DirectFactors> factors;
        switch (sparse_lu_dtype(this->m_matrix.scalar_type()))
        {
            case at::kFloat:
                factors = std::make_unique<SparseLU<float>>();
                break;
            case at::kDouble:
                factors = std::make_unique<SparseLU<double>>();
                break;
            case at::kComplexFloat:
                factors = std::make_unique<SparseLU<std::complex<float>>>();
                break;
            case at::kComplexDouble:
                factors = std::make_unique<SparseLU<std::complex<double>>>();
                break;
            default:
                throw std::invalid_argument("Unsupported SparseLU matrix dtype");
        }
        factors->factorize(this->m_matrix);
        this->m_sparse_lu = std::move(factors);
    }

    void SparseSolver::_handle_pardiso_failure(const std::exception &p_error)
    {
        this->m_pardiso.reset();
        if (this->m_backend == Backend::pardiso)
        {
            throw;
        }
        log_message(LogLevel::warning,
                    c10::str("PARDISO failed, retrying this matrix with Eigen::SparseLU: ", p_error.what()));
        TORCH_WARN_ONCE("PARDISO failed, retrying this matrix with Eigen::SparseLU: ", p_error.what());
        this->m_backend = Backend::scipy;
    }

    torch::Tensor SparseSolver::_solve_array(const torch::Tensor &p_rhs)
    {
        this->_factorize();
        if (this->m_pardiso)
        {
            try
            {
                const auto result = this->m_pardiso->solve(p_rhs);
                if (!torch::isfinite(result).all().item<bool>())
                {
                    throw std::runtime_error("non-finite solution");
                }
                return result;
            }
            catch (const std::exception &error)
            {
                this->_handle_pardiso_failure(error);
                this->_factorize();
            }
        }
        return this->m_sparse_lu->solve(p_rhs);
    }

    torch::Tensor SparseSolver::_solve_cg(const torch::Tensor &p_rhs,
                                          const torch::Tensor &p_x0,
                                          double p_tol,
                                          int64_t p_max_iter) const
    {
        const at::NoGradGuard guard;
        if (p_x0.defined() && p_x0.sizes() != p_rhs.sizes())
        {
            throw std::invalid_argument("CG initial guess must have the same shape as the right-hand side");
        }
        if (p_max_iter < 0 || p_tol < 0)
        {
            throw std::invalid_argument("CG requires nonnegative max_iter and tol");
        }
        const auto device = p_rhs.device();
        auto b = p_rhs.to(device);
        auto dtype = c10::promoteTypes(this->m_matrix.scalar_type(), b.scalar_type());
        if (!at::isFloatingType(dtype) && !at::isComplexType(dtype))
        {
            dtype = c10::get_default_dtype_as_scalartype();
        }
        const auto matrix = this->m_matrix.to(device, dtype);
        b = b.to(dtype);
        auto x = p_x0.defined() ? p_x0.to(device, dtype).clone() : torch::zeros_like(b);
        if (b.dim() == 1)
        {
            x = SparseSolver::_cg_vector(matrix, b, x, p_tol, p_max_iter);
        }
        else
        {
            for (int64_t col = 0; col < b.size(1); ++col)
            {
                x.select(1, col).copy_(
                    SparseSolver::_cg_vector(matrix, b.select(1, col), x.select(1, col), p_tol, p_max_iter));
            }
        }
        return p_rhs.is_floating_point() && x.is_floating_point() ? x.to(p_rhs.scalar_type()) : x;
    }

    torch::Tensor SparseSolver::_cg_vector(const torch::Tensor &p_matrix,
                                           const torch::Tensor &p_b,
                                           torch::Tensor p_x,
                                           double p_tol,
                                           int64_t p_max_iter)
    {
        const auto norm_b_sq = torch::real(torch::vdot(p_b, p_b));
        if ((norm_b_sq == 0).item<bool>())
        {
            return torch::zeros_like(p_b);
        }
        auto r = p_b - torch::mm(p_matrix, p_x.unsqueeze(1)).squeeze(1);
        auto p = r;
        auto rsold = torch::real(torch::vdot(r, r));
        const auto threshold = p_tol * norm_b_sq;
        if ((rsold <= threshold).item<bool>())
        {
            return p_x;
        }
        for (int64_t _ = 0; _ < p_max_iter; ++_)
        {
            const auto Ap = torch::mm(p_matrix, p.unsqueeze(1)).squeeze(1);
            const auto alpha = rsold / torch::real(torch::vdot(p, Ap));
            p_x = p_x + alpha * p;
            r = r - alpha * Ap;
            const auto rsnew = torch::real(torch::vdot(r, r));
            if ((rsnew <= threshold).item<bool>())
            {
                break;
            }
            p = r + (rsnew / rsold) * p;
            rsold = rsnew;
        }
        return p_x;
    }
}  // namespace torchfea
