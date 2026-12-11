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
    class BaseSurface;
    class SurfaceRuntime;

    /// Topology and named selections in local node numbering.
    struct PartDefinition final : ComponentDefinition
    {
        /// Creates an empty part definition with shared element blocks.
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

        std::map<std::string, std::shared_ptr<BaseElement>> m_elements; ///< Shared source element blocks.
        std::map<std::string, std::vector<int64_t>> m_node_sets;        ///< Zero-based local node indices.
        std::map<std::string, std::vector<int64_t>> m_element_sets;     ///< Part-local element labels.
        std::map<std::string, std::vector<std::pair<std::vector<int64_t>, int64_t>>>
            m_surfaces; ///< Element-label groups paired with zero-based Abaqus face numbers; S1 is 0.
    };

    /// Geometric design inputs of a shared reference mesh.
    struct PartParameters final : ComponentParameters
    {
        /// Copies the reference geometry into isolated CPU tensor storage.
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
        torch::Tensor m_nodes; ///< Floating reference coordinates [node,3].
    };

    /// Reference calculation snapshot shared by the instances of one part and runtime generation.
    class PartRuntime : public Runtime
    {
    public:
        torch::Tensor m_nodes; ///< Independent float64 calculation coordinates [node,3], retaining
                               ///< the input graph.
        std::map<std::string, std::shared_ptr<const BaseElementRuntime>>
            m_elements_runtimes; ///< One read-only runtime per source element block on this device.
        std::map<std::string, std::vector<std::shared_ptr<const SurfaceRuntime>>>
            m_surfaces_runtimes; ///< Named T3, T6, Q4 and Q8 reference calculations.

        /// Copies the reference geometry to its calculation device.
        ///
        /// @param[in] p_parameters Reference-coordinate inputs copied before numerical preparation.
        /// @param[in] p_device Calculation device; omission uses CPU.
        PartRuntime(const PartParameters &p_parameters,
                    torch::Device p_device = torch::kCPU);
    };

    /// Shared reference mesh with element-owned materials.
    class Part final
        : public TypedComponent<PartDefinition, PartParameters, PartRuntime>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected CPU copy of reference nodes [node,3].
        torch::Tensor get_nodes() const;

        /// Retains the shared reference surface blocks for one named Abaqus selection.
        ///
        /// @param[in] p_name Surface key in this part definition; update must have resolved the selection.
        /// @param[in] p_device Calculation device of the requested surface blocks.
        /// @return Part-owned read-only blocks, retained independently of subsequent part cache replacement.
        std::vector<std::shared_ptr<const SurfaceRuntime>> get_surfaces(const std::string &p_name, torch::Device p_device = torch::kCPU) const;

        /// Extracts the nodes of each selected element face in the original Abaqus winding order.
        ///
        /// @param[in] p_name Registered surface containing element-label groups and zero-based face numbers.
        /// @return Independent local node rows, retaining triangular, quadrilateral and midside nodes.
        std::vector<std::vector<int64_t>> get_surface_connectivity(const std::string &p_name) const;

        /// Clears reference geometry, element, material and face runtimes on every device.
        void clear_runtimes() override;

        /// Refreshes the shared part-reference element and surface calculation snapshot.
        ///
        /// @param[in] p_device Runtime calculation device; omission uses CPU.
        /// @return Shared part snapshot on the requested device.
        std::shared_ptr<const PartRuntime> build_runtimes(torch::Device p_device = torch::kCPU);

        /// Builds the element and surface branches of one device tree.
        ///
        /// @param[in] p_device Target calculation device.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Part snapshot shared by its placements.
        std::shared_ptr<const PartRuntime> build_runtimes(torch::Device p_device, RuntimeBuild &p_build);

    private:
        std::map<std::string, std::vector<std::shared_ptr<BaseSurface>>> m_surfaces; ///< Interpolation groups of each Abaqus selection.
    };
} // namespace torchfea
