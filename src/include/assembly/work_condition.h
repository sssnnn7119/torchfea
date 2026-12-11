#pragma once

#include "assembly/loads/base.h"
#include "solver/static/result.h"

#include <map>
#include <memory>
#include <string>

namespace torchfea
{
    /// Absolute target loads and accepted reduced coordinates for one solve step.
    struct WorkCondition
    {
        std::string m_name;  ///< Unique step name in the solver.
        std::map<std::string, std::shared_ptr<const LoadParameters>>
            m_load_parameters;  ///< Named load targets.
        torch::Tensor m_gc;     ///< Converged reduced displacement on CPU, undefined before convergence.
        StaticResult m_result{};  ///< Latest accepted state, including progress of an incomplete step.
    };
}  // namespace torchfea
