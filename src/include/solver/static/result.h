#pragma once
#include "solver/sparse_solver.h"
namespace torchfea
{
    /// Accepted state of one solve step.
    struct StaticResult
    {
        torch::Tensor m_gc;                       ///< Last accepted reduced coordinates.
        bool m_converged = false;                 ///< True when the target is reached.
        double m_factor = 0.;                     ///< Accepted fraction of parent-to-target loading.
        std::shared_ptr<SparseSolver> m_adjoint;  ///< Cached transpose tangent factors.
    };
}  // namespace torchfea
