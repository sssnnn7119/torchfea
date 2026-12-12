#pragma once

#include "assembly/loads/base.h"

namespace torchfea
{
    class PenaltyJoint;

    /// Common inputs for compliant connections between reference points.
    struct PenaltyJointParameters : LoadParameters
    {
        using Model = PenaltyJoint; ///< Model interface for this family.

        torch::Tensor m_k; ///< Positive penalty coefficient.
        torch::Tensor m_connection_point; ///< Shared global connection position [3].
    };

    /// Reference points joined by a relative motion constraint.
    struct PenaltyJointDefinition : LoadDefinition
    {
        using Model = PenaltyJoint; ///< Model interface for this family.

        std::string m_rp_name1; ///< First reference point carrying the local axes.
        std::string m_rp_name2; ///< Second reference point.
    };

    /// Relative translation and principal rotation in the first point's frame.
    class PenaltyJointRuntime : public BaseLoadRuntime
    {
    public:
        using Model = PenaltyJoint; ///< Model interface for this family.

        /// @param[in] p_definition Endpoint names.
        /// @param[in] p_runtime Assembly containing the two reference points.
        PenaltyJointRuntime(const PenaltyJointDefinition &p_definition, const AssemblyRuntime &p_runtime);

        /// @param[in,out] p_mask Activation mask for both six-coordinate endpoints.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Negative penalty energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Generalized forces and moments at the endpoints.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Endpoint forces and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        torch::Tensor m_node1; ///< First reference position.
        torch::Tensor m_node2; ///< Second reference position.
        torch::Tensor m_indices_force; ///< Twelve global endpoint coordinates.
        torch::Tensor m_indices_tangent; ///< Global 12 by 12 tangent scatter.

        /// @param[in] p_q1 First translation and rotation.
        /// @param[in] p_q2 Second translation and rotation.
        /// @return Relative six-component motion.
        torch::Tensor _relative_motion(const torch::Tensor &p_q1, const torch::Tensor &p_q2) const;

        /// @param[in] p_coordinates Both endpoint displacements.
        /// @return Relative motion, its Jacobian and its Hessian.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _motion_derivatives(
            const torch::Tensor &p_coordinates) const;

        /// @return Map from six motions to penalized components.
        virtual torch::Tensor _projector() const = 0;

        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Include geometric and material stiffness.
        /// @return External force and optional tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Base model for penalty joints.
    class PenaltyJoint : public BaseLoad
    {
    public:
        using Model = PenaltyJoint; ///< Model interface.
        using Definition = PenaltyJointDefinition; ///< Shared target selection.
        using Parameters = PenaltyJointParameters; ///< Common continuous parameters.
        using Runtime = PenaltyJointRuntime; ///< Common calculation interface.
    };
} // namespace torchfea
