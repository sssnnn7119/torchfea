#pragma once
#include "model/elements/base.h"
#include <map>

namespace torchfea
{
    /// Topology and named selections in local node numbering.
    struct PartDefinition final : ComponentDefinition
    {
        std::map<std::string, std::shared_ptr<BaseElement>> m_elements;  ///< Named element blocks.
        std::map<std::string, torch::Tensor> m_node_sets;  ///< Zero-based local node indices [n].
        std::map<std::string, torch::Tensor> m_surfaces;   ///< Oriented triangle connectivity [face,3].
    };
    /// Geometric design variables.
    struct PartParameters final : ComponentParameters
    {
        /// @param[in] p_nodes Floating reference coordinates [node,xyz].
        explicit PartParameters(torch::Tensor p_nodes) : m_nodes(std::move(p_nodes))
        {
        }
        torch::Tensor m_nodes;  ///< Reference geometry retaining its graph.
    };
    /// Shared reference mesh with element-owned materials.
    class Part final : public TypedComponent<PartDefinition, PartParameters>
    {
    public:
        using TypedComponent::TypedComponent;
        /// @return Validated graph-connected reference node tensor [node,3].
        const torch::Tensor &get_nodes() const;
    };
}  // namespace torchfea
