#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
#include <string>

namespace torchfea
{
    /// Stores the equilibrium coordinates and the identities shared by solver results.
    struct BaseResult
    {
        bool m_converged = false;
        std::optional<std::string> m_model_hash;
        std::optional<std::string> m_compatibility_hash;
        at::Tensor m_GC;
    };
} // namespace torchfea
