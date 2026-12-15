#pragma once

#include "assembly/loads/base.h"

namespace torchfea
{
    class PenaltyJoint;

    /// Common inputs for compliant connections between reference points.
    struct PenaltyJointParameters : LoadParameters
    {
        using Model = PenaltyJoint; ///< Model interface for this family.

        /// @return Independent stiffness scalar.
        torch::Tensor get_k() const { return this->_get_field(0, 1); }

        /// @param[in] p_k New stiffness.
        void set_k(const torch::Tensor &p_k) { this->_set_field(0, 1, p_k, 4); }

        /// @return Independent connection point vector [3].
        torch::Tensor get_connection_point() const { return this->_get_field(1, 3); }

        /// @param[in] p_connection_point New connection point.
        void set_connection_point(const torch::Tensor &p_connection_point)
        {
            this->_set_field(1, 3, p_connection_point, 4);
        }
    };

    /// Reference points joined by a relative motion constraint.
    struct PenaltyJointDefinition : LoadDefinition
    {
        using Model = PenaltyJoint; ///< Model interface for this family.

        std::string m_rp_name1; ///< First reference point carrying the local axes.
        std::string m_rp_name2; ///< Second reference point.
    };

    /// Base model for penalty joints.
    class PenaltyJoint : public BaseLoad
    {
    public:
        using Model = PenaltyJoint;                ///< Model interface.
        using Definition = PenaltyJointDefinition; ///< Shared target selection.
        using Parameters = PenaltyJointParameters; ///< Common continuous parameters.

        torch::Tensor m_node1;           ///< First reference position.
        torch::Tensor m_node2;           ///< Second reference position.
        torch::Tensor m_force_indices;   ///< Twelve global endpoint coordinates.
        torch::Tensor m_tangent_indices; ///< Global 12 by 12 tangent scatter.

        /// Activates translations and rotations at both ends so the joint can evaluate relative motion.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Borrows the reference point names shared by both joint types.
        ///
        /// @return Common endpoint selection of the concrete joint.
        const PenaltyJointDefinition &get_definition() const override = 0;

        /// Computes the negative penalty energy of the constrained relative motion at the connection point.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Negative penalty energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Transfers the joint reaction at the connection point to both endpoints as forces and moments.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Generalized forces and moments at the endpoints.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false).m_force;
        }

        /// Linearizes both endpoint reactions, including the change of the joint frame and moment arms.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Endpoint forces and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true);
        }

        /// Caches both endpoint positions and the full force and tangent indices common to penalty joints.
        void prepare() override;

        /// Selects which components of the relative motion contribute to the penalty.
        ///
        /// @return Map from six motions to penalized components.
        virtual torch::Tensor _projector() const = 0;

    private:
        /// Differentiates the relative motion with respect to both reference points' twelve coordinates.
        ///
        /// @param[in] p_coordinates Both endpoint displacements.
        /// @return Relative motion, its Jacobian and its Hessian.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _motion_derivatives(
            const torch::Tensor &p_coordinates) const;

        /// Maps the projected joint penalty back to the two endpoints and optionally differentiates the endpoint
        /// forces.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @param[in] p_tangent Include geometric and material stiffness.
        /// @return External force and optional tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };
} // namespace torchfea
