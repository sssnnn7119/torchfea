#include "solver/sparse_solver.h"
#include "utils/tensor.h"
#include <ATen/core/grad_mode.h>
#include <torch/library.h>
#include <Eigen/SparseLU>
#ifdef TORCHFEA_USE_PARDISO
#include <Eigen/PardisoSupport>
#endif
#include <mutex>
#include <limits>
#include <stdexcept>

namespace torchfea
{
    namespace
    {
        /// Solves one right-hand side, using the Hermitian inner product for complex systems.
        Tensor solve_column(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                            double p_tolerance, int64_t p_max_iterations)
        {
            const auto norm_squared = at::real(at::vdot(p_rhs, p_rhs));
            if (norm_squared.item<double>() == 0)
                return at::zeros_like(p_rhs);
            auto solution = p_initial;
            auto residual = p_rhs - at::mm(p_matrix, solution.unsqueeze(1)).squeeze(1);
            auto direction = residual;
            auto squared = at::real(at::vdot(residual, residual));
            const auto threshold = p_tolerance * norm_squared;
            for (int64_t iteration = 0; iteration < p_max_iterations; ++iteration)
            {
                if ((squared <= threshold).item<bool>())
                    break;
                const auto image = at::mm(p_matrix, direction.unsqueeze(1)).squeeze(1);
                const auto step = squared / at::real(at::vdot(direction, image));
                solution = solution + step * direction;
                residual = residual - step * image;
                const auto next = at::real(at::vdot(residual, residual));
                direction = residual + (next / squared) * direction;
                squared = next;
            }
            return solution;
        }

        /// Solves sparse linear systems with conjugate gradients.
        /// @param[in] p_matrix Square coefficient matrix.
        /// @param[in] p_rhs One column or a matrix of right-hand sides.
        /// @param[in] p_initial Initial guesses with the same shape as the right-hand sides.
        /// @param[in] p_tolerance Relative tolerance on the squared residual norm.
        /// @param[in] p_max_iterations Maximum iterations per right-hand side.
        /// @return Solutions in right-hand-side order.
        Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                                  double p_tolerance, int64_t p_max_iterations)
        {
            at::NoGradGuard guard;
            TORCH_CHECK_VALUE(p_initial.sizes() == p_rhs.sizes(),
                              "CG initial guess must have the same shape as the right-hand side");
            TORCH_CHECK_VALUE((p_rhs.dim() == 1 || p_rhs.dim() == 2) && p_matrix.dim() == 2 &&
                                  p_matrix.size(0) == p_rhs.size(0) && p_matrix.size(1) == p_rhs.size(0),
                              "Invalid CG dimensions");
            TORCH_CHECK_VALUE(p_tolerance >= 0 && p_max_iterations >= 0,
                              "CG requires nonnegative max_iter and tol");
            if (p_rhs.dim() == 1)
                return solve_column(p_matrix, p_rhs, p_initial, p_tolerance, p_max_iterations);
            auto result = at::empty_like(p_rhs);
            for (int64_t column = 0; column < p_rhs.size(1); ++column)
                result.select(1, column).copy_(solve_column(p_matrix, p_rhs.select(1, column),
                                                            p_initial.select(1, column), p_tolerance,
                                                            p_max_iterations));
            return result;
        }
        /// Adapts a public RHS and optional initial guess to the matrix solve precision and device.
        Tensor solve_cg(const Tensor &p_matrix, const Tensor &p_rhs, const std::optional<Tensor> &p_initial,
                        c10::Device p_device, double p_tolerance, int64_t p_max_iterations, bool p_preserve_dtype)
        {
            auto dtype = at::promote_types(p_matrix.scalar_type(), p_rhs.scalar_type());
            if (!c10::isFloatingType(dtype) && !c10::isComplexType(dtype))
                dtype = c10::get_default_dtype_as_scalartype();
            const auto rhs = p_rhs.to(p_device, dtype);
            const auto initial = p_initial ? p_initial->to(rhs).clone() : at::zeros_like(rhs);
            auto result = conjugate_gradient(p_matrix.to(p_device, dtype), rhs, initial, p_tolerance, p_max_iterations);
            if (p_preserve_dtype && p_rhs.is_floating_point() && result.is_floating_point())
                return result.to(at::kCPU, p_rhs.scalar_type());
            return result.cpu();
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("solve_cg", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(solve_cg)));
            m.def("conjugate_gradient(Tensor matrix, Tensor rhs, Tensor initial, float tol, int max_iter) -> "
                  "Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(conjugate_gradient)));
        }
    } // namespace

    struct SparseSolver::State
    {
        using Matrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
        Matrix m_matrix;
        Eigen::SparseLU<Matrix> m_lu;
#ifdef TORCHFEA_USE_PARDISO
        Eigen::PardisoLU<Matrix> m_pardiso;
#endif
        bool m_use_pardiso = false;
        bool m_require_pardiso = false;
        mutable std::mutex m_mutex;

        /// Factors the full nonsymmetric matrix with Eigen SparseLU.
        void factorize_eigen()
        {
            this->m_lu.compute(this->m_matrix);
            TORCH_CHECK(this->m_lu.info() == Eigen::Success, "Eigen SparseLU factorization failed");
            this->m_use_pardiso = false;
        }
    };

    SparseSolver::SparseSolver(SparseBackend p_backend) : m_backend(p_backend) {}
    SparseSolver::~SparseSolver() = default;

    void SparseSolver::factorize(const Tensor &p_tangent)
    {
        TORCH_CHECK_VALUE(p_tangent.is_sparse() && p_tangent.dim() == 2 && p_tangent.size(0) == p_tangent.size(1),
                          "Expected a square COO tangent");
        const auto matrix = p_tangent.detach().to(at::kCPU, at::kDouble).coalesce();
        constexpr auto capacity = std::numeric_limits<int>::max();
        TORCH_CHECK_VALUE(matrix.size(0) <= capacity && matrix._nnz() <= capacity,
                          "Direct sparse solve exceeds 32-bit capacity");
        auto state = std::make_unique<State>();
        state->m_require_pardiso = this->m_backend == SparseBackend::Pardiso;
        const auto coordinate_data = matrix.indices();
        const auto value_data = matrix.values();
        const auto indices = coordinate_data.accessor<int64_t, 2>();
        const auto values = value_data.accessor<double, 1>();
        std::vector<Eigen::Triplet<double, int>> entries;
        entries.reserve(matrix._nnz());
        for (int64_t i = 0; i < matrix._nnz(); ++i)
            entries.emplace_back(indices[0][i], indices[1][i], values[i]);
        state->m_matrix.resize(matrix.size(0), matrix.size(1));
        state->m_matrix.setFromTriplets(entries.begin(), entries.end());
        state->m_matrix.makeCompressed();
#ifdef TORCHFEA_USE_PARDISO
        if (this->m_backend != SparseBackend::Eigen)
        {
            state->m_pardiso.compute(state->m_matrix);
            state->m_use_pardiso = state->m_pardiso.info() == Eigen::Success;
            TORCH_CHECK(!state->m_require_pardiso || state->m_use_pardiso, "Eigen PardisoLU factorization failed");
        }
#else
        TORCH_CHECK_VALUE(!state->m_require_pardiso, "PARDISO was not enabled in this build");
#endif
        if (!state->m_use_pardiso)
            state->factorize_eigen();
        this->m_state = std::move(state);
    }

    Tensor SparseSolver::solve(const Tensor &p_rhs) const
    {
        return this->solve_system(p_rhs, false);
    }

    Tensor SparseSolver::solve_transposed(const Tensor &p_rhs) const
    {
        return this->solve_system(p_rhs, true);
    }

    Tensor SparseSolver::solve_system(const Tensor &p_rhs, bool p_transpose) const
    {
        TORCH_CHECK_VALUE(this->m_state && (p_rhs.dim() == 1 || p_rhs.dim() == 2) &&
                              p_rhs.size(0) == this->m_state->m_matrix.rows(),
                          "Right-hand side dimensions do not match the matrix");
        if (!p_rhs.numel())
            return at::empty_like(p_rhs);
        auto &state = *this->m_state;
        const auto dtype = p_rhs.is_floating_point() ? p_rhs.scalar_type() : at::kDouble;
        const auto rows = state.m_matrix.rows();
        const auto columns = p_rhs.dim() == 1 ? 1 : p_rhs.size(1);
        const auto host = p_rhs.to(at::kCPU, at::kDouble).reshape({rows, columns}).t().contiguous();
        auto result = at::empty_like(host);
        const Eigen::Map<const Eigen::MatrixXd> rhs(host.const_data_ptr<double>(), rows, columns);
        Eigen::Map<Eigen::MatrixXd> solution(result.mutable_data_ptr<double>(), rows, columns);
        const std::lock_guard lock(state.m_mutex);
#ifdef TORCHFEA_USE_PARDISO
        if (state.m_use_pardiso)
        {
            state.m_pardiso.pardisoParameterArray()[11] = p_transpose ? 2 : 0;
            solution = state.m_pardiso.solve(rhs);
            if (state.m_pardiso.info() == Eigen::Success && solution.allFinite())
                return result.t().reshape_as(p_rhs).to(p_rhs.device(), dtype);
            TORCH_CHECK(!state.m_require_pardiso, "Eigen PardisoLU solve failed");
            state.factorize_eigen();
        }
#endif
        if (p_transpose)
            solution = state.m_lu.transpose().solve(rhs);
        else
            solution = state.m_lu.solve(rhs);
        TORCH_CHECK(state.m_lu.info() == Eigen::Success && solution.allFinite(), "Eigen SparseLU solve failed");
        return result.t().reshape_as(p_rhs).to(p_rhs.device(), dtype);
    }

    Tensor SparseSolver::_solve_cg(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                                    double p_tol, int64_t p_max_iter)
    {
        return conjugate_gradient(p_matrix, p_rhs, p_initial, p_tol, p_max_iter);
    }
} // namespace torchfea
