#pragma once

#include "part/elements/base.h"
#include "part/surface/surface.h"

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

        /// Copies the reference mesh into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        PartParameters(const PartParameters &p_source) : PartParameters(p_source.m_nodes) {}

        /// Takes ownership of the source tensor handles without copying their data.
        PartParameters(PartParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        PartParameters &operator=(PartParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        PartParameters &operator=(const PartParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the reference mesh fields for initialization without linking the model to the source graph.
        ///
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
        uint8_t m_order = 1;         ///< Values above one promote linear solid blocks to quadratic interpolation.

        /// Stores the input coordinates and the requested order for later mesh construction.
        ///
        /// @param[in] p_parameters Initial reference coordinates.
        /// @param[in] p_order Requested solid interpolation order, one by default.
        explicit PartDefinition(PartParameters p_parameters, uint8_t p_order = 1)
            : m_parameters(std::move(p_parameters)), m_order(p_order) {}

        /// @return Named node sets in zero-based part-local numbering.
        const auto &get_node_sets() const noexcept { return this->m_node_sets; }

        /// Adds a node selection without replacing an existing set.
        /// @param[in] p_rows Zero-based local node indices.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated as NodeSet_N when omitted.
        std::string add_node_set(std::vector<int64_t> p_rows, std::string p_name = {})
        {
            if (p_name.empty())
            {
                std::size_t index = 0;
                do
                {
                    p_name = "NodeSet_" + std::to_string(index++);
                } while (this->m_node_sets.contains(p_name));
            }
            TORCH_CHECK(this->m_node_sets.emplace(p_name, std::move(p_rows)).second,
                        "Duplicate node set: ", p_name);
            return p_name;
        }

        /// Stores or replaces a node selection.
        /// @param[in] p_rows Zero-based local node indices.
        /// @param[in] p_name Explicit node set name.
        void set_node_set(std::vector<int64_t> p_rows, const std::string &p_name)
        {
            TORCH_CHECK(!p_name.empty(), "Expected a named node set.");
            this->m_node_sets.insert_or_assign(p_name, std::move(p_rows));
        }

        /// Adds an element to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template <class D>
        std::string add_element(D p_definition, std::string p_name = {})
        {
            return _add(this->m_elements_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a surface to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        std::string add_surface(SurfaceDefinition p_definition, std::string p_name = {})
        {
            return _add(this->m_surfaces_def, std::move(p_definition), std::move(p_name));
        }

        /// @return Read-only registry of named elements.
        const auto &get_elements() const noexcept { return this->m_elements_def; }

        /// Retains an existing immutable element definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_element(std::shared_ptr<const ElementDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named element definition.");
            this->m_elements_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named element existed.
        bool delete_element(const std::string &p_name) { return this->m_elements_def.erase(p_name) != 0; }

        /// @return Read-only registry of named surfaces.
        const auto &get_surfaces() const noexcept { return this->m_surfaces_def; }

        /// Retains an existing immutable surface definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_surface(std::shared_ptr<const SurfaceDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named surface definition.");
            this->m_surfaces_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named surface existed.
        bool delete_surface(const std::string &p_name) { return this->m_surfaces_def.erase(p_name) != 0; }

        /// Creates the part, expands its connectivity if requested and resolves its named surfaces.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<Part> create_component() const;

        /// Writes the persistent fields of PartDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores PartDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const PartDefinition> deserialize(archive::Reader &p_in);

    private:
        std::map<std::string, std::vector<int64_t>> m_node_sets; ///< Zero-based local node indices.
        std::map<std::string, std::shared_ptr<const ElementDefinition>>
            m_elements_def;                                      ///< Element definitions by block name.
        std::map<std::string, std::shared_ptr<const SurfaceDefinition>>
            m_surfaces_def; ///< Named selections of local element faces.
    };

    /// Reference calculation snapshot shared by the instances of one part and runtime generation.
    class PartRuntime : public Runtime
    {
    public:
        using Model = Part; ///< Model preparing this snapshot.

        std::map<std::string, std::vector<int64_t>> m_node_sets; ///< Resolved local selections.
        torch::Tensor m_nodes;                                   ///< Float64 coordinates [node,3] including differentiable midside nodes.
        std::map<std::string, std::shared_ptr<BaseElementRuntime>>
            m_elements_runtime; ///< One runtime per source element block on this device.
        std::map<std::string, std::shared_ptr<SurfaceRuntime>>
            m_surfaces_runtime; ///< Named T3, T6, Q4 and Q8 reference calculations.

        /// Activates translations for every face group in the named surface using the part's local numbering.
        ///
        /// @param[in] p_name Surface selection from this part.
        /// @param[in,out] p_mask Local independent-coordinate mask.
        void set_surface_dofs(const std::string &p_name, torch::Tensor &p_mask) const;

        /// Activates all three translations for each local node referenced by an element or face.
        ///
        /// @param[in] p_rows Local element or face connectivity.
        /// @param[in,out] p_mask Local independent-coordinate mask.
        static void set_node_dofs(const std::vector<std::vector<int64_t>> &p_rows, torch::Tensor &p_mask);

        /// Selects all face blocks of a named surface on this snapshot.
        ///
        /// @param[in] p_name Surface name in this part.
        /// @return Read-only face blocks shared with the load runtimes.
        std::vector<std::shared_ptr<const BaseSurfaceRuntime>> get_surfaces(const std::string &p_name) const;

    private:
        /// Creates the node table, including shared edge midpoints, before numbering any instances.
        ///
        /// @param[in] p_part Source geometry and shared edge numbering, read only during construction.
        /// @param[in] p_device Calculation device selected by the assembly.
        explicit PartRuntime(const Part &p_part, torch::Device p_device);

        /// Evaluates reference element and face geometry once per shared part after numbering.
        void initialize() override;

        friend class AssemblyRuntime;
        friend class Part;
    };

    /// Shared reference mesh with element-owned materials.
    class Part final : public Component, public std::enable_shared_from_this<Part>
    {
    public:
        static constexpr auto m_exterior_name = "part_extern"; ///< Generated single-occurrence faces.

        using Model = Part;                ///< Concrete model.
        using Definition = PartDefinition; ///< Persistent inputs.
        using Parameters = PartParameters; ///< Working inputs.
        using Runtime = PartRuntime;       ///< Prepared snapshot.

        /// Reads the source mesh definition before any runtime node interpolation.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent source coordinates before midpoint interpolation, retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Copies the supplied parameters for the next runtime build. Existing runtimes keep their values.
        ///
        /// @param[in] p_parameters Source coordinates in the original node numbering, retaining autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Computes reference coordinates and selections from current inputs without creating a runtime.
        ///
        /// @param[in] p_device Device for the coordinates.
        /// @return Float64 nodes and node sets including any midside nodes, for assembly or INP export.
        std::pair<torch::Tensor, std::map<std::string, std::vector<int64_t>>>
        get_reference_mesh(torch::Device p_device) const;

        /// Accesses the existing reference mesh runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared reference mesh for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's reference mesh runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Locates the owning assembly without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// Keeps the model identity stable by disabling copy construction.
        Part(const Part &) = delete;

        /// Disallows assignment so references to the existing model remain valid.
        Part &operator=(const Part &) = delete;

        /// Looks up a solid or custom element block by its part-local name.
        ///
        /// @param[in] p_name Registered element block.
        /// @return Live element model, including its working material.
        BaseElement &get_element(const std::string &p_name)
        {
            return *this->m_elements.at(p_name);
        }

        /// Looks up a solid or custom element block by its part-local name.
        ///
        /// @param[in] p_name Registered element block.
        /// @return Read-only element model.
        const BaseElement &get_element(const std::string &p_name) const
        {
            return *this->m_elements.at(p_name);
        }

        /// Selects a named surface owned by this part.
        /// @param[in] p_name Surface definition name.
        /// @return Working surface with its interpolation groups.
        Surface &get_surface(const std::string &p_name) { return *this->m_surfaces.at(p_name); }

        /// Reads a named surface owned by this part.
        /// @param[in] p_name Surface definition name.
        /// @return Read-only working surface.
        const Surface &get_surface(const std::string &p_name) const { return *this->m_surfaces.at(p_name); }

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected CPU coordinates [node,3] in the original numbering.
        torch::Tensor get_nodes() const;

        /// Resolves faces even before the part is bound to an assembly.
        /// @param[in] p_name Surface name.
        /// @return Part-local connectivity in selection order.
        std::vector<std::vector<int64_t>> get_surface_connectivity(const std::string &p_name) const;

        /// Releases the snapshots of this model and its children.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const PartDefinition> m_definiition;                        ///< Retained topology.
        PartParameters m_parameters;                                                ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PartRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent;                                     ///< Direct model owner.

        torch::Tensor m_midpoint_edges;                                 ///< Flattened source endpoint pairs in generated node order.
        std::map<std::string, std::vector<int64_t>> m_node_sets;        ///< Expanded selections for promoted blocks.
        std::map<std::string, std::shared_ptr<BaseElement>> m_elements; ///< Element models owned by block name.
        std::map<std::string, std::shared_ptr<Surface>>
            m_surfaces; ///< Interpolation groups of each Abaqus selection.

        /// Constructs the part topology, including any promoted elements and named surface groups.
        ///
        /// @param[in] p_definition Mesh topology, initial geometry and element definitions.
        explicit Part(std::shared_ptr<const PartDefinition> p_definition);

        /// Builds quadratic connectivity and records shared edges before extracting surfaces.
        void _convert_linear_to_quadratic_elements();

        /// Binds this part and its elements, materials and surfaces.
        ///
        /// @param[in] p_parent Assembly that owns this part.
        void bind_parent(std::weak_ptr<const Assembly> p_parent);

        /// Registers the mesh nodes and node sets needed to number instances, deferring integration data.
        ///
        /// @param[in] p_device Device on which to create the node table.
        /// @return Unnumbered part runtime shared by all placements on this device.
        std::shared_ptr<PartRuntime> create_runtime(torch::Device p_device);

        friend struct PartDefinition;
        friend class Assembly;
    };
} // namespace torchfea
