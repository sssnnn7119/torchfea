#pragma once

#include "assembly/loads/base.h"

#include <map>
#include <memory>
#include <string>

namespace torchfea
{
    /// Owns a step's targets or the interpolated loads of a single worker.
    struct WorkCondition
    {
        std::string m_name; ///< Unique step name in the solver.
        std::map<std::string, std::shared_ptr<const LoadParameters>>
            m_load_parameters; ///< Parameters indexed by load name.
    };
} // namespace torchfea
