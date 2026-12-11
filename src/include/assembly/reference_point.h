#pragma once

#include "component.h"

namespace torchfea
{
    /// A reference point receives its name from the registry.
    struct ReferencePointDefinition final : ComponentDefinition
    {
    };

    /// Undeformed position of a six-coordinate reference point.
    struct ReferencePointParameters final : ComponentParameters
    {
        /// Copies the reference point position into isolated storage.
        ///
        /// @param[in] p_node Floating global reference position [3].
        explicit ReferencePointParameters(const torch::Tensor &p_node) : m_node(_clone_tensor(p_node))
        {
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent position storage retaining its autograd graph.
        ReferencePointParameters clone() const
        {
            return ReferencePointParameters(this->m_node);
        }
        torch::Tensor m_node;  ///< Floating global reference position [3].
    };

    /// Reference point position prepared for the current calculation device.
    struct ReferencePointRuntime
    {
        torch::Tensor m_node;  ///< Independent float64 reference position [3], retaining its input graph.
    };

    /// Three translations and three rotation-vector components.
    class ReferencePoint final
        : public TypedComponent<ReferencePointDefinition, ReferencePointParameters, ReferencePointRuntime>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Copies the prepared reference position used by calculations.
        ///
        /// @return Independent float64 position [3] on the runtime device, retaining the input graph.
        torch::Tensor get_node() const;

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override
        {
            return 6;
        }

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;
    };
}  // namespace torchfea
