#pragma once
#include "model/component.h"
namespace torchfea
{
    /// A reference point receives its name from the registry.
    struct ReferencePointDefinition final : ComponentDefinition
    {
    };
    /// Undeformed position of a six-coordinate reference point.
    struct ReferencePointParameters final : ComponentParameters
    {
        /// @param[in] p_node Global reference position [3].
        explicit ReferencePointParameters(torch::Tensor p_node) : m_node(std::move(p_node))
        {
        }
        torch::Tensor m_node;  ///< Global reference position.
    };
    /// Three translations and three rotation-vector components.
    class ReferencePoint final : public TypedComponent<ReferencePointDefinition, ReferencePointParameters>
    {
    public:
        using TypedComponent::TypedComponent;
        int get_num_rgc_dofs() const override
        {
            return 6;
        }
        void update(const Assembler &p_assembler) override;
    };
}  // namespace torchfea
