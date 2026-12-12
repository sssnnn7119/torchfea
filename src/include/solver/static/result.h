#pragma once
#include <torch/types.h>

#include <string>

namespace torchfea
{
    /// Accepted state of one solve step.
    struct StaticResult
    {
        torch::Tensor m_gc;                 ///< Last accepted reduced coordinates on CPU.
        bool m_converged = false;           ///< True when the target is reached.
        double m_factor = 0.;               ///< Accepted fraction of parent-to-target loading.
        std::string m_backend = "not_run";  ///< Final Newton backend for this work condition.
        torch::Device m_execution_device{torch::kCPU};  ///< Worker device, meaningful for executed steps.
    };
}  // namespace torchfea
