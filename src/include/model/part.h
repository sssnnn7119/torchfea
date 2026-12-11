#pragma once

#include "model/elements/base.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Topology and named selections in local node numbering.
    struct PartDefinition final : ComponentDefinition
    {
        std::map<std::string, std::shared_ptr<BaseElement>> m_elements;  ///< Named element blocks.
        std::map<std::string, std::vector<int64_t>> m_node_sets;         ///< Zero-based local node indices.
        std::map<std::string, std::vector<std::array<int64_t, 3>>>
            m_surfaces;  ///< Oriented triangles containing three zero-based local node indices.
    };

    /// Geometric design inputs of a shared reference mesh.
    struct PartParameters final : ComponentParameters
    {
        /// Copies the reference geometry into isolated tensor storage.
        ///
        /// @param[in] p_nodes Floating reference coordinates [node,3], copied with their graph.
        explicit PartParameters(const torch::Tensor &p_nodes) : m_nodes(_clone_tensor(p_nodes))
        {
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Field-wise independent copy retaining the input graph.
        PartParameters clone() const
        {
            return PartParameters(this->m_nodes);
        }
        torch::Tensor m_nodes;  ///< Floating reference coordinates [node,3].
    };

    /// Shared reference mesh with element-owned materials.
    class Part final : public TypedComponent<PartDefinition, PartParameters, EmptyRuntime>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected copy of reference nodes [node,3].
        torch::Tensor get_nodes() const;
    };
}  // namespace torchfea
