#pragma once

namespace torchfea::detail
{
    class TensorGraph;
}

namespace torchfea
{
    /// Common polymorphic base of the Python model's Serializable hierarchy.
    class Serializable
    {
      public:
        /// Releases a model object through its polymorphic base.
        virtual ~Serializable() = default;

        /// Enumerates tensor-backed instance attributes during recursive solver cleanup.
        ///
        /// @param[in,out] p_graph Traversal retaining the set of objects already visited.
        virtual void detach_tensor_attributes(detail::TensorGraph &p_graph) {}
    };
} // namespace torchfea
