#include "solver/sparse_solver.h"
#include <stdexcept>

namespace torchfea
{
    void SparseSolver::factorize(const Sparse &p_tangent)
    {
        m_factor.compute(p_tangent);
        if (m_factor.info() != Eigen::Success)
        {
            throw std::runtime_error("Failed to factorize the stiffness matrix");
        }
    }
    Vector SparseSolver::solve(const Vector &p_rhs) const
    {
        const std::lock_guard lock(m_solve_mutex);
        const Vector solution = m_factor.solve(p_rhs);
        if (m_factor.info() != Eigen::Success || !solution.allFinite())
        {
            throw std::runtime_error("Failed to solve the reduced linear system");
        }
        return solution;
    }
} // namespace torchfea
