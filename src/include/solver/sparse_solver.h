#pragma once
#include "types/sparse.h"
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
        // PARDISO updates its workspace while solving with retained factors.
        mutable std::mutex m_solve_mutex;

      public:
        /// Computes the sparse symmetric factorization for subsequent right-hand sides.
        /// @param[in] p_tangent Reduced equilibrium tangent.
        void factorize(const Sparse &p_tangent);
        /// Solves with the current factors, including concurrent adjoints on one result.
        /// @param[in] p_rhs Right-hand side in reduced coordinates.
        /// @return Solution in reduced coordinates.
        Vector solve(const Vector &p_rhs) const;
    };
} // namespace torchfea
