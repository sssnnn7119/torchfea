#pragma once

#include "assembly/loads/base.h"
#include "part/surface/base_surface.h"

namespace torchfea
{
    class ContactBase;
    class Instance;

    /// Continuous contact inputs in force-Jacobian column order.
    struct ContactBaseParameters : LoadParameters
    {
        using Model = ContactBase; ///< Model interface for this family.

        /// Checks the common angle interval and distance cutoffs before applying contact.
        void validate() const;

        /// @return Independent penalty distance f scalar.
        torch::Tensor get_penalty_distance_f() const { return this->_get_field(0, 1); }

        /// @param[in] p_penalty_distance_f New penalty distance f.
        void set_penalty_distance_f(const torch::Tensor &p_penalty_distance_f)
        {
            this->_set_field(0, 1, p_penalty_distance_f, 6);
        }

        /// @return Independent penalty factor f scalar.
        torch::Tensor get_penalty_factor_f() const { return this->_get_field(1, 1); }

        /// @param[in] p_penalty_factor_f New penalty factor f.
        void set_penalty_factor_f(const torch::Tensor &p_penalty_factor_f)
        {
            this->_set_field(1, 1, p_penalty_factor_f, 6);
        }

        /// @return Independent penalty start g scalar.
        torch::Tensor get_penalty_start_g() const { return this->_get_field(2, 1); }

        /// @param[in] p_penalty_start_g New penalty start g.
        void set_penalty_start_g(const torch::Tensor &p_penalty_start_g)
        {
            this->_set_field(2, 1, p_penalty_start_g, 6);
        }

        /// @return Independent penalty end g scalar.
        torch::Tensor get_penalty_end_g() const { return this->_get_field(3, 1); }

        /// @param[in] p_penalty_end_g New penalty end g.
        void set_penalty_end_g(const torch::Tensor &p_penalty_end_g) { this->_set_field(3, 1, p_penalty_end_g, 6); }

        /// @return Independent penalty threshold h scalar.
        torch::Tensor get_penalty_threshold_h() const { return this->_get_field(4, 1); }

        /// @param[in] p_penalty_threshold_h New penalty threshold h.
        void set_penalty_threshold_h(const torch::Tensor &p_penalty_threshold_h)
        {
            this->_set_field(4, 1, p_penalty_threshold_h, 6);
        }

        /// @return Independent penalty ratio h scalar.
        torch::Tensor get_penalty_ratio_h() const { return this->_get_field(5, 1); }

        /// @param[in] p_penalty_ratio_h New penalty ratio h.
        void set_penalty_ratio_h(const torch::Tensor &p_penalty_ratio_h)
        {
            this->_set_field(5, 1, p_penalty_ratio_h, 6);
        }
    };

    /// Discrete search and batching controls.
    struct ContactBaseDefinition : LoadDefinition
    {
        using Model = ContactBase; ///< Model interface for this family.

        double m_mesh_size = 1.;         ///< Padding added to the search radius.
        int64_t m_pair_batch_size = 256; ///< Maximum number of active face pairs per batch.
    };

    /// Base model for surface contact.
    class ContactBase : public BaseLoad
    {
    public:
        using Model = ContactBase;                ///< Model interface.
        using Definition = ContactBaseDefinition; ///< Shared target selection.
        using Parameters = ContactBaseParameters; ///< Common continuous parameters.

        /// Geometry of one side in the assembly frame.
        struct Side
        {
            torch::Tensor m_nodes;                                    ///< Reference coordinates [node,3].
            int64_t m_offset = 0;                                     ///< First global displacement index.
            std::vector<std::weak_ptr<const BaseSurface>> m_surfaces; ///< Face groups.

            /// Caches the placed reference nodes and displacement offset after numbering.
            /// @param[in] p_instance Placement supplying the contact geometry on CPU.
            void prepare(const Instance &p_instance);
        };

        Side m_first;                        ///< First contact side.
        Side m_second;                       ///< Second side, shared with the first for self-contact.
        bool m_self = false;                 ///< Exclude initially adjacent faces and count unordered pairs once.
        double m_initial_detect_ratio = 1.5; ///< Search radius multiplier.
        double m_ignore_min_normal = .5;     ///< Lower normal threshold for self-contact.
        double m_ignore_max_normal = 1.5;    ///< Upper normal threshold for self-contact.

        /// @return Contact search controls and target selections shared by all workers.
        const ContactBaseDefinition &get_definition() const override = 0;

        /// Sums the contact work of active pairs without assembling a force or tangent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Negative integrated contact penalty.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Accumulates pair reactions on the contacting surface nodes without forming second derivatives.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Equal and opposite face contributions.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false, nullptr).m_force;
        }

        /// Evaluates nodal reactions and their COO derivatives for the same active contact pairs.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Contact forces and all four tangent blocks per pair.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true, nullptr);
        }

    protected:
        /// Links a contact side to the face groups owned by the target part.
        /// @param[in,out] p_side New or transferred contact geometry.
        /// @param[in] p_instance Placed instance name.
        /// @param[in] p_surface Named surface on its part.
        void _bind_side(ContactBase::Side &p_side, const std::string &p_instance, const std::string &p_surface) const;

    private:
        /// Finds active face pairs and evaluates their penalty in batches. A non-null energy output selects the
        /// energy-only path.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @param[in] p_tangent Include second derivatives.
        /// @param[out] p_energy Accumulate energy only if non-null.
        /// @return Force and optional tangent, empty for an energy query.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent, torch::Tensor *p_energy) const;
    };
} // namespace torchfea
