#pragma once

#include "assembly/loads/base.h"
#include "part/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    class ContactBase;

    /// Continuous contact inputs in force-Jacobian column order.
    struct ContactBaseParameters : LoadParameters
    {
        using Model = ContactBase; ///< Model interface for this family.

        torch::Tensor m_penalty_distance_f; ///< Distance scale of repulsion.
        torch::Tensor m_penalty_factor_f; ///< Exponent of repulsion.
        torch::Tensor m_penalty_start_g; ///< Normal alignment transition start.
        torch::Tensor m_penalty_end_g; ///< Normal alignment transition end.
        torch::Tensor m_penalty_threshold_h; ///< Interaction cutoff distance.
        torch::Tensor m_penalty_ratio_h; ///< Relative distance transition width.
    };

    /// Discrete search and batching controls.
    struct ContactBaseDefinition : LoadDefinition
    {
        using Model = ContactBase; ///< Model interface for this family.

        double m_mesh_size = 1.; ///< Padding added to the search radius.
        int64_t m_pair_batch_size = 256; ///< Maximum number of active face pairs per batch.
    };

    /// Batched Gaussian-pair contact with discrete midpoint search.
    class ContactBaseRuntime : public BaseLoadRuntime
    {
    public:
        using Model = ContactBase; ///< Model interface for this family.

        /// @param[in,out] p_mask Activation mask for all selected face nodes.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Negative integrated contact penalty.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Equal and opposite face contributions.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Contact forces and all four tangent blocks per pair.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    protected:
        /// Geometry of one side in the assembly frame.
        struct Side
        {
            torch::Tensor m_nodes; ///< Reference coordinates [node,3].
            int64_t m_offset; ///< First global displacement index.
            std::vector<std::shared_ptr<const SurfaceRuntime>> m_surfaces_runtime; ///< Face groups.
        };

        Side m_first; ///< First contact side.
        Side m_second; ///< Second side, shared with the first for self-contact.
        bool m_self = false; ///< Exclude initially adjacent faces and count unordered pairs once.
        double m_ratio = 1.5; ///< Search radius multiplier.
        double m_min_normal = .5; ///< Lower normal threshold for self-contact.
        double m_max_normal = 1.5; ///< Upper normal threshold for self-contact.

        /// @param[in] p_definition Shared search parameters.
        /// @param[in] p_runtime Assembly providing placement and coordinate numbering.
        ContactBaseRuntime(const ContactBaseDefinition &p_definition, const AssemblyRuntime &p_runtime);

        /// @param[in] p_runtime Assembly providing the named instance.
        /// @param[in] p_instance Target instance.
        /// @param[in] p_surface Target surface on this instance.
        /// @return Reference geometry for all interpolation orders on the named surface.
        static Side _side(const AssemblyRuntime &p_runtime, const std::string &p_instance,
                          const std::string &p_surface);

    private:
        double m_mesh_size; ///< Search radius padding.
        int64_t m_pair_batch_size; ///< Requested active pair batch size.

        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Include second derivatives.
        /// @param[out] p_energy Accumulate energy only if non-null.
        /// @return Force and optional tangent, empty for an energy query.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent, torch::Tensor *p_energy) const;
    };

    /// Base model for surface contact.
    class ContactBase : public BaseLoad
    {
    public:
        using Model = ContactBase; ///< Model interface.
        using Definition = ContactBaseDefinition; ///< Shared target selection.
        using Parameters = ContactBaseParameters; ///< Common continuous parameters.
        using Runtime = ContactBaseRuntime; ///< Common calculation interface.
    };
} // namespace torchfea
