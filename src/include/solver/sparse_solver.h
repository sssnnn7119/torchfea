#pragma once
#include <ATen/core/Tensor.h>
#include <memory>
namespace torchfea
{
    enum class SparseBackend { Auto, Pardiso, Eigen };

    /// Factors general sparse systems through Eigen's LU interfaces.
    class SparseSolver
    {
        SparseBackend m_backend;
        struct State;
        std::unique_ptr<State> m_state;

        /// Solves the direct or transposed system using the retained factors.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @param[in] p_transpose Solves the transposed system when true.
        /// @return Solution in reduced coordinates.
        at::Tensor solve_system(const at::Tensor &p_rhs, bool p_transpose) const;

      public:
        /// Creates an unfactorized sparse direct solver.
        /// @param[in] p_backend Preferred Eigen factorization, with automatic fallback when requested.
        explicit SparseSolver(SparseBackend p_backend = SparseBackend::Auto);
        /// Frees retained direct factors.
        ~SparseSolver();
        /// Computes a sparse factorization for subsequent right-hand sides.
        /// @param[in] p_tangent Reduced equilibrium tangent.
        void factorize(const at::Tensor &p_tangent);
        /// Solves with the current factors, including concurrent adjoints on one result.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @return Solution in reduced coordinates.
        at::Tensor solve(const at::Tensor &p_rhs) const;
        /// Solves the transposed system with the current factors.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @return Solution in reduced coordinates.
        at::Tensor solve_transposed(const at::Tensor &p_rhs) const;

        /// Solves a sparse system with conjugate gradients.
        /// @param[in] p_matrix Sparse coefficient matrix.
        /// @param[in] p_rhs Vector or matrix of right-hand sides.
        /// @param[in] p_initial Initial guess matching the right-hand sides.
        /// @param[in] p_tol Squared relative residual tolerance.
        /// @param[in] p_max_iter Maximum iterations per column.
        /// @return Solutions on the right-hand side device.
        static at::Tensor _solve_cg(const at::Tensor &p_matrix, const at::Tensor &p_rhs, const at::Tensor &p_initial,
                                    double p_tol, int64_t p_max_iter);
    };
} // namespace torchfea
