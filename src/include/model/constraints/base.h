#pragma once
#include "model/obj_base.h"
#include <span>

namespace torchfea
{
    class Assembly;

    /// Contributes dependent coordinates to the assembly's constraint reduction.
    class BaseConstraint : public BaseObj
    {
      public:
        /// Assigns the nodes controlled by the constraint.
        /// @param[in] p_assembly Assembly providing the placed nodes and named sets.
        /// @param[in] p_reference_count Number of available reference points.
        /// @param[in,out] p_owners Controlling reference-point index per node, or -1 for independent nodes.
        virtual void assign_owners(const Assembly &p_assembly, size_t p_reference_count,
                                   std::span<int> p_owners) const = 0;
    };
} // namespace torchfea
