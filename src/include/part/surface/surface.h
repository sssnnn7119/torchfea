#pragma once

#include "part/surface/base_surface.h"

#include <string>
#include <typeinfo>

namespace torchfea
{
    /// One side of selected rows in a named solid block.
    struct SurfaceGroup
    {
        std::string m_element_name;             ///< Block name in the owning part.
        std::vector<int64_t> m_element_indices; ///< Zero-based rows in that block.
        int64_t m_face;                         ///< Zero-based local side, S1 is zero.

        /// @return Whether both groups select the same element rows and local side.
        bool operator==(const SurfaceGroup &) const = default;
    };

    /// Continuous inputs reserved for the named surface.
    struct SurfaceParameters final : EmptyParameters
    {
        using Model = Surface; ///< Owner of the model inputs.
    };

    /// Named selection of solid faces, independent of the interpolation order.
    struct SurfaceDefinition final : ComponentDefinition, std::enable_shared_from_this<SurfaceDefinition>
    {
        using Model = Surface;              ///< Working model.
        using Parent = Part;                ///< Owning part.
        SurfaceParameters m_parameters;     ///< Initial model inputs.
        std::vector<SurfaceGroup> m_groups; ///< Face selections in input order.

        /// Collects block-local selections into a single surface.
        /// @param[in] p_groups Ordered groups of faces.
        explicit SurfaceDefinition(std::vector<SurfaceGroup> p_groups = {}) : m_groups(std::move(p_groups)) {}

        /// Resolves the selection against the actual interpolation order.
        /// @param[in] p_part Part containing the promoted or original element blocks.
        /// @return Surface owning its face interpolation groups.
        std::shared_ptr<Surface> create_component(const Part &p_part) const
        {
            return this->clone()->_create_component(p_part);
        }

        /// @return Independent SurfaceDefinition snapshot.
        std::shared_ptr<const SurfaceDefinition> clone() const { return std::make_shared<SurfaceDefinition>(*this); }

        /// Writes the persistent fields of SurfaceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const override;

        /// Restores SurfaceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const SurfaceDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @param[in] p_part Resolved owner of the selected faces.
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<Surface> _create_component(const Part &p_part) const;
        friend class Part;
    };

    /// Named surface owned by a part and shared by its pressure and contact consumers.
    class Surface final : public Component, public std::enable_shared_from_this<Surface>
    {
    public:
        using Definition = SurfaceDefinition; ///< Block-local selection.
        using Parameters = SurfaceParameters; ///< Component inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<Surface> shallow_copy(torch::Device p_device) const;

        /// @return Number of interpolation groups in this selection.
        std::size_t get_num_faces() const noexcept { return this->m_faces.size(); }

        /// @param[in] p_index Interpolation group in T3, T6, Q4, Q8 order.
        /// @return Read-only geometry of the selected group.
        const BaseSurface &get_face(std::size_t p_index) const { return *this->m_faces.at(p_index); }

        /// Triangulates every face group without inserting additional vertices.
        /// @return Part-local int64 node indices [triangle,3] on the calculation device.
        torch::Tensor get_triangle_mesh() const;

        /// Integrates each group after the assembly has numbered the coordinates.
        void prepare() override;

        /// @return Persistent face selections.
        const Definition &get_definition() const override { return *this->m_definition; }
        /// @return Empty parameter record for this surface.
        Parameters get_parameters() const { return {}; }
        /// @return Weak reference to the owning part.
        std::weak_ptr<const Part> get_parent() const noexcept { return this->m_parent; }
        /// @return Face-node rows in definition order, including promoted midside nodes.
        std::vector<std::vector<int64_t>> get_connectivity() const;

    private:
        std::shared_ptr<const Definition> m_definition;    ///< Retained face selection.
        std::weak_ptr<const Part> m_parent;                ///< Direct owner.
        std::vector<std::shared_ptr<BaseSurface>> m_faces; ///< Interpolation groups.

        /// Creates an empty destination for shallow_copy().
        Surface() = default;

        /// @param[in] p_definition Retained face selection.
        /// @param[in] p_part Part with resolved element topology.
        Surface(std::shared_ptr<const Definition> p_definition, const Part &p_part);
        /// @param[in] p_parent Direct owner of this surface.
        void bind_parent(std::weak_ptr<const Part> p_parent);

        friend struct SurfaceDefinition;
        friend class Part;
    };
} // namespace torchfea
