#pragma once
#include <cstddef>

namespace torchfea
{
    /// Participates in the assembly's redundant generalized-coordinate layout.
    class BaseObject
    {
      public:
        /// Returns the number of redundant degrees of freedom owned by this object.
        virtual std::size_t redundant_dof_count() const { return 0; }
        /// Releases an owned model object.
        virtual ~BaseObject() = default;
    };
} // namespace torchfea
