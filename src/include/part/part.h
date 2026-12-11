#pragma once

#include "part/elements/base.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class SurfaceRuntime;

    /// Topology and named selections in local node numbering.
    struct PartDefinition final : ComponentDefinition
    {
        /// Creates an empty part definition owning its element blocks exclusively.
        PartDefinition() = default;

        /// Requires ownership transfer when reusing a part definition.
        ///
        /// @param[in] p_definition Source whose element blocks cannot be implicitly shared by copying.
        PartDefinition(const PartDefinition &p_definition) = delete;

        /// Transfers the element blocks and named selections from another definition.
        ///
        /// @param[in,out] p_definition Source relinquishing ownership of its element blocks.
        PartDefinition(PartDefinition &&p_definition) noexcept = default;

        /// Requires ownership transfer when replacing a part definition.
        ///
        /// @param[in] p_definition Source whose owned element blocks cannot be copied.
        /// @return This definition; copy assignment is disabled.
        PartDefinition &operator=(const PartDefinition &p_definition) = delete;

        /// Replaces the element blocks and selections by transferring ownership.
        ///
        /// @param[in,out] p_definition Source relinquishing ownership of its element blocks.
        /// @return This definition after ownership transfer.
        PartDefinition &operator=(PartDefinition &&p_definition) noexcept = default;

        std::map<std::string, std::unique_ptr<BaseElement>> m_elements;  ///< Exclusively owned source blocks.
        std::map<std::string, std::vector<int64_t>> m_node_sets;         ///< Zero-based local node indices.
        std::map<std::string, std::vector<int64_t>> m_element_sets;      ///< Part-local element labels.
        std::map<std::string, std::vector<std::pair<std::vector<int64_t>, int64_t>>>
            m_surfaces;  ///< Element-label groups paired with zero-based Abaqus face numbers; S1 is 0.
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

    /// Reference calculation snapshot shared by the instances of one part and runtime generation.
    class PartRuntime
    {
    public:
        torch::Tensor m_nodes;  ///< Source identity used only during update to validate reference caches.
        torch::Tensor m_reference_nodes;  ///< Independent float64 calculation coordinates [node,3], retaining
                                          ///< the input graph.
        std::vector<std::unique_ptr<const BaseElementRuntime>>
            m_elements;  ///< Exclusively owned standalone element calculations.
        std::map<std::string, std::vector<std::shared_ptr<const SurfaceRuntime>>>
            m_surfaces;  ///< Named T3, T6, Q4 and Q8 reference calculations.

        /// Prepares standalone reference geometry and nested element and surface calculations.
        ///
        /// @param[in] p_definition Source topology, element types and material assignments.
        /// @param[in] p_parameters Reference-coordinate inputs copied before numerical preparation.
        /// @param[in] p_device Calculation device; omission uses the coordinate input device.
        /// @param[in] p_previous Optional immutable snapshot supplying reusable surface caches.
        void update(const PartDefinition &p_definition, const PartParameters &p_parameters,
                    std::optional<torch::Device> p_device = {},
                    std::shared_ptr<const PartRuntime> p_previous = {});
    };

    /// Shared reference mesh with element-owned materials.
    class Part final
        : public TypedComponent<PartDefinition, PartParameters, std::shared_ptr<const PartRuntime>>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected copy of reference nodes [node,3].
        torch::Tensor get_nodes() const;

        /// Retains the shared reference surface blocks for one named Abaqus selection.
        ///
        /// @param[in] p_name Surface key in this part definition; update must have resolved the selection.
        /// @return Part-owned read-only blocks, retained independently of subsequent part cache replacement.
        std::vector<std::shared_ptr<const SurfaceRuntime>> get_surfaces(const std::string &p_name) const;

        /// Extracts the nodes of each selected element face in the original Abaqus winding order.
        ///
        /// @param[in] p_name Registered surface containing element-label groups and zero-based face numbers.
        /// @return Independent local node rows, retaining triangular, quadrilateral and midside nodes.
        std::vector<std::vector<int64_t>> get_surface_connectivity(const std::string &p_name) const;

        /// Refreshes the shared part-reference element and surface calculation snapshot.
        ///
        /// @param[in] p_device Calculation device; omission uses the source coordinate device.
        /// Unchanged reference surfaces are reused while element material snapshots are refreshed.
        void update(std::optional<torch::Device> p_device = {});
    };
}  // namespace torchfea
