#pragma once

#include "assembly/loads/base.h"

#include <map>
#include <memory>
#include <string>

namespace torchfea
{
    /// Absolute target loads for a named solve step.
    struct WorkCondition
    {
        std::string m_name;  ///< Unique step name in the solver.
        std::map<std::string, std::shared_ptr<const LoadParameters>>
            m_load_parameters;  ///< Named load targets.
    };
}  // namespace torchfea
