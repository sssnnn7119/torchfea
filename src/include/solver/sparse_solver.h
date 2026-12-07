#pragma once
#include "types/sparse.h"
#include <Eigen/SparseLU>
#include <mutex>
#include <c10/core/Device.h>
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
        Vector m_previous_direction;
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
        Vector solve_system(const Vector &p_rhs, bool p_transpose) const;

      public:
        /// Computes a sparse factorization for subsequent right-hand sides.
        /// @param[in] p_tangent Reduced equilibrium tangent.
        void factorize(const Sparse &p_tangent);
        /// Solves with the current factors, including concurrent adjoints on one result.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @return Solution in reduced coordinates.
        Vector solve(const Vector &p_rhs) const;
        /// Solves the transposed system with the current factors.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @return Solution in reduced coordinates.
        Vector solve_transposed(const Vector &p_rhs) const;

        /// Solves the diagonally scaled Newton system, retaining the last direction for CUDA CG.
        ///
        /// @param[in,out] p_matrix Reduced tangent, scaled in place.
        /// @param[in] p_residual Reduced force imbalance.
        /// @param[in] p_device Execution device for iterative solves.
        /// @param[in] p_previous_alpha Last accepted step length, or zero on the first iteration.
        /// @return Diagonally scaled Newton system, retaining the last direction for CUDA CG.
        Vector newton_step(Sparse &p_matrix, const Vector &p_residual, c10::Device p_device = c10::kCPU,
                           double p_previous_alpha = 1);
    };
} // namespace torchfea
