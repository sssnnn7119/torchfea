#pragma once

namespace torchfea
{
    /// Polymorphic base for finite element analysis results.
    class BaseResult
    {
      public:
        /// Releases a result through its polymorphic base.
        virtual ~BaseResult() = default;
    };
} // namespace torchfea
