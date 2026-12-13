#pragma once

#include "part/surface/base_surface.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    /// One side of selected rows in a named solid block.
    struct SurfaceGroup
    {
        std::string m_element_name; ///< Block name in the owning part.
        std::vector<int64_t> m_element_indices; ///< Zero-based rows in that block.
        int64_t m_face; ///< Zero-based local side, S1 is zero.

        bool operator==(const SurfaceGroup &) const = default;
    };

    /// Continuous inputs reserved for the named surface.
    struct SurfaceParameters final : EmptyParameters
    {
        using Model = Surface; ///< Owner of the working inputs.
    };

    /// Named selection of solid faces, independent of the interpolation order.
    struct SurfaceDefinition final : ComponentDefinition, std::enable_shared_from_this<SurfaceDefinition>
    {
        using Model = Surface; ///< Working model.
        using Parent = Part; ///< Owning part.
        SurfaceParameters m_parameters; ///< Initial working inputs.
        std::vector<SurfaceGroup> m_groups; ///< Face selections in input order.

        /// Collects block-local selections into a single surface.
        /// @param[in] p_groups Ordered groups of faces.
        explicit SurfaceDefinition(std::vector<SurfaceGroup> p_groups = {}) : m_groups(std::move(p_groups)) {}

        /// Resolves the selection against the actual interpolation order.
        /// @param[in] p_part Part containing the promoted or original element blocks.
        /// @return Surface owning its face interpolation groups.
        std::shared_ptr<Surface> create_component(const Part &p_part) const;

        /// Writes the persistent fields of SurfaceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SurfaceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const SurfaceDefinition> deserialize(archive::Reader &p_in);
    };

    /// Device snapshot of all face interpolation families on a named surface.
    class SurfaceRuntime final : public Runtime
    {
    public:
        using Model = Surface; ///< Owning component.
        std::vector<std::shared_ptr<BaseSurfaceRuntime>> m_faces_runtime; ///< T3, T6, Q4 and Q8 groups.

        /// Triangulates every face group without inserting additional vertices.
        /// @return Part-local int64 node indices [triangle,3] on the runtime device.
        torch::Tensor get_triangle_mesh() const;

    private:
        /// Integrates each group after the assembly has numbered the coordinates.
        void initialize() override;

        friend class Surface;
        friend class PartRuntime;
    };

    /// Named surface owned by a part and shared by its pressure and contact consumers.
    class Surface final : public Component, public std::enable_shared_from_this<Surface>
    {
    public:
        using Definition = SurfaceDefinition; ///< Block-local selection.
        using Parameters = SurfaceParameters; ///< Working inputs.
        using Runtime = SurfaceRuntime; ///< Prepared face groups.

        /// @return Persistent face selections.
        const Definition &get_definition() const override { return *this->m_definiition; }
        /// @return Independent copy of the working parameters.
        Parameters get_parameters() const { return this->m_parameters; }
        /// @param[in] p_parameters Working inputs for subsequent builds.
        void set_parameters(const ComponentParameters &p_parameters) override;
        /// @return Weak reference to the owning part.
        std::weak_ptr<const Part> get_parent() const noexcept { return this->m_parent; }
        /// @return Face-node rows in definition order, including promoted midside nodes.
        std::vector<std::vector<int64_t>> get_connectivity() const;
        /// Triangulates the working topology before runtime construction.
        /// @return Part-local int64 node indices [triangle,3] on CPU, including midside nodes.
        torch::Tensor get_triangle_mesh() const;
        /// @param[in] p_device Previously prepared device.
        /// @return Mutable surface snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;
        /// @param[in] p_device Previously prepared device.
        /// @return Read-only surface snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;
        /// Releases the device snapshots of the surface and its interpolation groups.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const Definition> m_definiition; ///< Retained face selection.
        Parameters m_parameters; ///< Editable continuous inputs.
        std::unordered_map<torch::Device, std::shared_ptr<Runtime>> m_runtimes; ///< Device snapshots.
        std::weak_ptr<const Part> m_parent; ///< Direct owner.
        std::vector<std::shared_ptr<BaseSurface>> m_faces; ///< Interpolation groups.

        /// @param[in] p_definition Retained face selection.
        /// @param[in] p_part Part with resolved element topology.
        Surface(std::shared_ptr<const Definition> p_definition, const Part &p_part);
        /// @param[in] p_parent Direct owner of this surface.
        void bind_parent(std::weak_ptr<const Part> p_parent);
        /// @param[in] p_nodes Runtime reference coordinates.
        /// @return Surface snapshot awaiting geometry preparation.
        std::shared_ptr<Runtime> create_runtime(const torch::Tensor &p_nodes);

        friend struct SurfaceDefinition;
        friend class Part;
    };
}  // namespace torchfea
