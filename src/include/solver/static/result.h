#pragma once
#include <torch/types.h>
#include <string>

namespace torchfea
{
    /// Accepted state of one solve step.
    struct StaticResult
    {
        torch::Tensor m_gc;                 ///< Last accepted reduced coordinates.
        bool m_converged = false;           ///< True when the target is reached.
        double m_factor = 0.;               ///< Accepted fraction of parent-to-target loading.
        std::string m_backend = "not_run";  ///< Final Newton backend for this work condition.
    };
}  // namespace torchfea
