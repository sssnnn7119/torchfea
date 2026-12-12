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

        /// Captures the search controls used by both contact types before surface preparation.
        ///
        /// @param[in] p_device Device of the assembly snapshot.
        /// @param[in] p_definition Contact search radius and pair batching controls.
        ContactBaseRuntime(torch::Device p_device, const std::shared_ptr<const ContactBaseDefinition> &p_definition);

        /// Sums the contact work of active pairs without assembling a force or tangent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Negative integrated contact penalty.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Accumulates pair reactions on the contacting surface nodes without forming second derivatives.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Equal and opposite face contributions.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates nodal reactions and their COO derivatives for the same active contact pairs.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Contact forces and all four tangent blocks per pair.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    protected:
        /// Geometry of one side in the assembly frame.
        struct Side
        {
            torch::Tensor m_nodes; ///< Reference coordinates [node,3].
            int64_t m_offset = 0; ///< First global displacement index.
            std::vector<std::weak_ptr<const SurfaceRuntime>> m_surfaces_runtime; ///< Face groups.
        };

        Side m_first; ///< First contact side.
        Side m_second; ///< Second side, shared with the first for self-contact.
        bool m_self = false; ///< Exclude initially adjacent faces and count unordered pairs once.
        double m_initial_detect_ratio = 1.5; ///< Search radius multiplier.
        double m_ignore_min_normal = .5; ///< Lower normal threshold for self-contact.
        double m_ignore_max_normal = 1.5; ///< Upper normal threshold for self-contact.

        /// Validates and stores the six contact fields in Jacobian column order.
        ///
        /// @param[in] p_parameters Contact or self-contact inputs for this step.
        void _set_contact_parameters(const ContactBaseParameters &p_parameters);

        /// Collects the placed nodes, global displacement offset and face groups for one contact surface.
        ///
        /// @param[in] p_instance Target instance.
        /// @param[in] p_surface Target surface on this instance.
        /// @return Reference geometry for all interpolation orders on the named surface.
        Side _side(const std::string &p_instance, const std::string &p_surface) const;

    private:
        double m_mesh_size = 0.; ///< Search radius padding.
        int64_t m_pair_batch_size = 0; ///< Requested active pair batch size.

        /// Finds active face pairs and evaluates their penalty in batches. A non-null energy output selects the
        /// energy-only path.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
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
