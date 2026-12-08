#pragma once

namespace torchfea
{
    /// Common polymorphic base of the Python model's Serializable hierarchy.
    class Serializable
    {
      public:
        virtual ~Serializable() = default;
    };
} // namespace torchfea
