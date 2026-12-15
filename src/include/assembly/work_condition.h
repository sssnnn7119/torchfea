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

        /// @return Independent CPU snapshot of every load without its computation graph.
        WorkCondition detached_copy() const;

        /// Writes the step name and the complete set of named load parameters.
        /// @param[in,out] p_out Solver or result archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores a target or accepted state.
        /// @param[in,out] p_in Solver or result archive member.
        /// @return Reconstructed condition, or an empty condition for an unknown load type.
        static WorkCondition deserialize(archive::Reader &p_in);
    };
} // namespace torchfea
