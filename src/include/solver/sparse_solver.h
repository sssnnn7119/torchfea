#pragma once
#include "types/sparse.h"
#include <ATen/core/Tensor.h>
#include <Eigen/SparseLU>
#include <mutex>
#ifdef TORCHFEA_USE_PARDISO
#include <Eigen/PardisoSupport>
#else
#include <Eigen/SparseCholesky>
#endif
namespace torchfea
{
    class SparseSolver
    {
#ifdef TORCHFEA_USE_PARDISO
        using Factor = Eigen::PardisoLDLT<Sparse, Eigen::Lower>;
#else
        using Factor = Eigen::SimplicialLDLT<Sparse>;
#endif
        Factor m_factor;
        mutable Eigen::SparseLU<Sparse> m_lu;
        bool m_use_lu = false;
        at::Tensor m_previous_direction;
        int m_low_alpha_count = 0;
        // PARDISO updates its workspace while solving with retained factors.
        mutable std::mutex m_solve_mutex;

        /// Factors the matrix with the appropriate direct solver.
        /// @param[in] p_tangent Reduced equilibrium tangent.
        /// @param[in] p_symmetric Whether the full matrix is symmetric within numerical tolerance.
        void factorize_direct(const Sparse &p_tangent, bool p_symmetric);

        /// Solves the direct or transposed system using the retained factors.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @param[in] p_transpose Solves the transposed system when true.
        /// @return Solution in reduced coordinates.
        at::Tensor solve_system(const at::Tensor &p_rhs, bool p_transpose) const;

      public:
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

        /// Solves the diagonally scaled Newton system, retaining the last direction for CUDA CG.
        ///
        /// @param[in] p_matrix Reduced sparse COO tangent on the execution device.
        /// @param[in] p_residual Reduced force imbalance.
        /// @param[in] p_previous_alpha Last accepted step length, or zero on the first iteration.
        /// @return Newton direction on the tangent device.
        at::Tensor newton_step(const at::Tensor &p_matrix, const at::Tensor &p_residual,
                               double p_previous_alpha = 1);
    };
} // namespace torchfea
