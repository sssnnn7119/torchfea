#pragma once

#include "part/elements/base.h"
#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchfea
{
    class Part;

    /// Geometric design inputs of a shared reference mesh.
    struct PartParameters final : ComponentParameters
    {
        using Model = Part; ///< Model accepting these inputs.

        torch::Tensor m_nodes; ///< Floating reference coordinates [node,3].

        /// Copies the reference geometry into isolated CPU tensor storage.
        ///
        /// @param[in] p_nodes Floating reference coordinates [node,3], copied with their graph.
        explicit PartParameters(const torch::Tensor &p_nodes) : m_nodes(_clone_tensor(p_nodes))
        {
        }

        /// @param[in] p_source Parameter fields to copy into independent storage.
        PartParameters(const PartParameters &p_source) : PartParameters(p_source.m_nodes) {}

        PartParameters(PartParameters &&) noexcept = default;

        PartParameters &operator=(PartParameters &&) noexcept = default;

        PartParameters &operator=(const PartParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// @return Independent initial values with no autograd history.
        PartParameters detached() const
        {
            return PartParameters(_detach_tensor(this->m_nodes));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Field-wise independent copy retaining the input graph.
        PartParameters clone() const
        {
            return PartParameters(this->m_nodes);
        }
    };

    /// Topology and named selections in local node numbering.
    struct PartDefinition final : ComponentDefinition, std::enable_shared_from_this<PartDefinition>
    {
        using Model = Part; ///< Model created by this definition.

        using Parent = Assembly; ///< Direct model owner.

        PartParameters m_parameters; ///< Initial reference geometry.
        uint8_t m_order = 1; ///< Values above one promote linear solid blocks to quadratic interpolation.
        std::map<std::string, std::shared_ptr<const ElementDefinition>>
            m_elements_def; ///< Element definitions by block name.
        std::map<std::string, std::vector<int64_t>> m_node_sets;    ///< Zero-based local node indices.
        std::map<std::string, std::vector<int64_t>> m_element_sets; ///< Part-local element labels.
        std::map<std::string, std::vector<std::pair<std::vector<int64_t>, int64_t>>>
            m_surfaces; ///< Element-label groups paired with zero-based Abaqus face numbers; S1 is 0.

        /// @param[in] p_parameters Initial reference coordinates.
        /// @param[in] p_order Requested solid interpolation order, one by default.
        explicit PartDefinition(PartParameters p_parameters, uint8_t p_order = 1)
            : m_parameters(std::move(p_parameters)), m_order(p_order) {}

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<Part> create_component() const;
    };

    /// Reference calculation snapshot shared by the instances of one part and runtime generation.
    class PartRuntime : public Runtime
    {
    public:
        using Model = Part; ///< Model preparing this snapshot.

        std::map<std::string, std::vector<int64_t>> m_node_sets; ///< Resolved local selections.
        torch::Tensor m_nodes; ///< Float64 coordinates [node,3] including differentiable midside nodes.
        std::map<std::string, std::shared_ptr<const BaseElementRuntime>>
            m_elements_runtime; ///< One read-only runtime per source element block on this device.
        std::map<std::string, std::vector<std::shared_ptr<const SurfaceRuntime>>>
            m_surfaces_runtime; ///< Named T3, T6, Q4 and Q8 reference calculations.

        /// Prepares coordinates and node sets before building element and surface runtimes.
        ///
        /// @param[in] p_part Source geometry and shared edge numbering, read only during construction.
        /// @param[in] p_device Calculation device; omission uses CPU.
        explicit PartRuntime(const Part &p_part, torch::Device p_device = torch::kCPU);
    };

    /// Shared reference mesh with element-owned materials.
    class Part final : public Component, public std::enable_shared_from_this<Part>
    {
    public:
        using Model = Part; ///< Concrete model.
        using Definition = PartDefinition; ///< Persistent inputs.
        using Parameters = PartParameters; ///< Working inputs.
        using Runtime = PartRuntime; ///< Prepared snapshot.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Independent source coordinates before midpoint interpolation, retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters Source coordinates in the original node numbering, retaining autograd history.
        void set_parameters(const Parameters &p_parameters);

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable concrete snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only concrete snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// @return Direct owner of this model.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// Binds this part and its elements, materials and surfaces.
        ///
        /// @param[in] p_parent Owning assembly, empty for a standalone part.
        void bind_parent(std::weak_ptr<const Assembly> p_parent = {});

        Part(const Part &) = delete;

        Part &operator=(const Part &) = delete;

        /// @param[in] p_name Registered element block.
        /// @return Live element model, including its working material.
        BaseElement &get_element(const std::string &p_name)
        {
            return *this->m_elements.at(p_name);
        }

        /// @param[in] p_name Registered element block.
        /// @return Read-only element model.
        const BaseElement &get_element(const std::string &p_name) const
        {
            return *this->m_elements.at(p_name);
        }

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected CPU coordinates [node,3] in the original numbering.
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

        /// Refreshes the shared part-reference element and surface calculation snapshot.
        ///
        /// @param[in] p_device Runtime calculation device; omission uses CPU.
        /// @return Shared part snapshot on the requested device.
        std::shared_ptr<const PartRuntime> build_runtimes(torch::Device p_device = torch::kCPU);

        /// Releases the snapshots of this model and its children.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const PartDefinition> m_definiition; ///< Retained topology.
        PartParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PartRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.

        torch::Tensor m_midpoint_edges; ///< Flattened source endpoint pairs in generated node order.
        std::map<std::string, std::vector<int64_t>> m_node_sets; ///< Expanded selections for promoted blocks.
        std::map<std::string, std::shared_ptr<BaseElement>> m_elements; ///< Element models owned by block name.
        std::map<std::string, std::vector<std::shared_ptr<BaseSurface>>>
            m_surfaces; ///< Interpolation groups of each Abaqus selection.

        /// @param[in] p_definition Mesh topology, initial geometry and element definitions.
        explicit Part(std::shared_ptr<const PartDefinition> p_definition);

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Builds quadratic connectivity and records shared edges before extracting surfaces.
        void _convert_linear_to_quadratic_elements();

        friend struct PartDefinition;
        friend class PartRuntime;
    };
} // namespace torchfea
