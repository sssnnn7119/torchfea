#pragma once

#include "part/elements/base.h"
#include "part/surface/surface.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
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
        explicit PartParameters(const torch::Tensor &p_nodes) : m_nodes(_clone_tensor(p_nodes)) {}

        /// Validates the user-supplied reference geometry before model construction or replacement.
        void validate() const;

        /// @return Source node count used when assigning model coordinates.
        int64_t get_node_count() const { return this->m_nodes.size(0); }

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
        PartParameters &operator=(const PartParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the reference mesh fields for initialization without linking the model to the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        PartParameters detached() const { return PartParameters(_detach_tensor(this->m_nodes)); }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Field-wise independent copy retaining the input graph.
        PartParameters clone() const { return PartParameters(this->m_nodes); }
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
            : m_parameters(std::move(p_parameters)), m_order(p_order)
        {
        }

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
            TORCH_CHECK(this->m_node_sets.emplace(p_name, std::move(p_rows)).second, "Duplicate node set: ", p_name);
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

        /// @param[in] p_name Node set to remove from future builds.
        /// @return Whether the named node set existed.
        bool delete_node_set(const std::string &p_name) { return this->m_node_sets.erase(p_name) != 0; }

        /// Adds an element to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template <class D> std::string add_element(D p_definition, std::string p_name = {})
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
        void serialize(archive::Writer &p_out) const override;

        /// Writes the same topology using the coordinates and block inputs of a working mesh.
        /// @param[in,out] p_out Destination for the model identity.
        /// @param[in] p_part Working mesh in this assembly.
        void write_inputs(archive::Writer &p_out, const Part &p_part) const;

        /// Restores PartDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const PartDefinition> deserialize(archive::Reader &p_in);

    private:
        std::map<std::string, std::vector<int64_t>> m_node_sets; ///< Zero-based local node indices.
        std::map<std::string, std::shared_ptr<const ElementDefinition>>
            m_elements_def; ///< Element definitions by block name.
        std::map<std::string, std::shared_ptr<const SurfaceDefinition>>
            m_surfaces_def; ///< Named selections of local element faces.
    };

    /// Shared reference mesh with element-owned materials.
    class Part final : public Component, public std::enable_shared_from_this<Part>
    {
    public:
        using Model = Part;                ///< Concrete model.
        using Definition = PartDefinition; ///< Persistent inputs.
        using Parameters = PartParameters; ///< Working inputs.

        torch::Tensor m_nodes; ///< Float64 coordinates [node,3] including differentiable midside nodes.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<Part> shallow_copy(torch::Device p_device) const;

        /// Selects all face blocks of a named surface on this snapshot.
        ///
        /// @param[in] p_name Surface name in this part.
        /// @return Read-only face blocks shared with loads.
        std::vector<std::shared_ptr<const BaseSurface>> get_surfaces(const std::string &p_name) const;

        /// Evaluates reference element and face geometry once per shared part after numbering.
        void prepare() override;

        /// @return Number of nodes after interpolation order conversion.
        int64_t get_node_count() const
        {
            return this->m_parameters->get_node_count() + static_cast<int64_t>(this->m_midpoint_edges->size() / 2);
        }

        /// @param[in] p_name Node set on the resolved mesh.
        /// @return Local node indices including promoted nodes.
        const std::vector<int64_t> &get_node_set(const std::string &p_name) const
        {
            return this->get_node_sets().at(p_name);
        }

        /// Activates coordinates used by each local element.
        /// @param[in,out] p_mask Part-local coordinate mask.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Activates all three translations for each local node referenced by an element or face.
        ///
        /// @param[in] p_rows Local element or face connectivity.
        /// @param[in,out] p_mask Local independent-coordinate mask.
        static void set_node_dofs(const std::vector<std::vector<int64_t>> &p_rows, std::span<uint8_t> p_mask);

        /// Activates translations for every face group in the named surface using the part's local numbering.
        ///
        /// @param[in] p_name Surface selection from this part.
        /// @param[in,out] p_mask Local independent-coordinate mask.
        void set_surface_dofs(const std::string &p_name, std::span<uint8_t> p_mask) const;

        static constexpr auto m_exterior_name = "part_extern"; ///< Generated single-occurrence faces.

        /// Reads the source mesh definition before any node interpolation.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent source coordinates before midpoint interpolation, retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters->clone(); }

        /// Copies the supplied parameters for the next preparation.
        ///
        /// @param[in] p_parameters Source coordinates in the original node numbering, retaining autograd history.
        /// @throws c10::Error If the parameter type or source coordinate shape changes.
        void set_parameters(const ComponentParameters &p_parameters);

        /// @return Independent float64 CPU coordinates with differentiable midside nodes.
        torch::Tensor get_reference_nodes() const;

        /// @return Model node sets including selections expanded during order promotion.
        const std::map<std::string, std::vector<int64_t>> &get_node_sets() const
        {
            return this->m_node_sets ? *this->m_node_sets : this->get_definition().get_node_sets();
        }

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
        BaseElement &get_element(const std::string &p_name) { return *this->m_elements.at(p_name); }

        /// Looks up a solid or custom element block by its part-local name.
        ///
        /// @param[in] p_name Registered element block.
        /// @return Read-only element model.
        const BaseElement &get_element(const std::string &p_name) const { return *this->m_elements.at(p_name); }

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
        torch::Tensor get_nodes() const { return this->get_parameters().m_nodes; }

        /// Resolves faces even before the part is bound to an assembly.
        /// @param[in] p_name Surface name.
        /// @return Part-local connectivity in selection order.
        std::vector<std::vector<int64_t>> get_surface_connectivity(const std::string &p_name) const
        {
            return this->get_surface(p_name).get_connectivity();
        }

    private:
        std::shared_ptr<const PartDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const PartParameters> m_parameters; ///< Independent working inputs.
        std::weak_ptr<const Assembly> m_parent;             ///< Direct model owner.

        std::shared_ptr<const std::vector<int64_t>> m_midpoint_edges = std::make_shared<
            const std::vector<int64_t>>(); ///< Flattened source endpoint pairs in generated node order.
        std::shared_ptr<const std::map<std::string, std::vector<int64_t>>>
            m_node_sets;                                                ///< Expanded selections for promoted blocks.
        std::map<std::string, std::shared_ptr<BaseElement>> m_elements; ///< Element models owned by block name.
        std::map<std::string, std::shared_ptr<Surface>> m_surfaces; ///< Interpolation groups of each Abaqus selection.

        /// Creates an empty destination for shallow_copy().
        Part() = default;

        /// Constructs the part topology, including any promoted elements and named surface groups.
        ///
        /// @param[in] p_definition Mesh topology, initial geometry and element definitions.
        explicit Part(std::shared_ptr<const PartDefinition> p_definition);

        /// Builds quadratic connectivity and records shared edges before extracting surfaces.
        void _convert_linear_to_quadratic_elements();

        /// Links elements and surfaces once this part has shared ownership.
        void _bind_children();

        /// @param[in] p_parent Assembly that owns this part.
        void bind_parent(std::weak_ptr<const Assembly> p_parent) { this->m_parent = std::move(p_parent); }

        friend class Instance;
        friend struct PartDefinition;
        friend class Assembly;
    };
} // namespace torchfea
