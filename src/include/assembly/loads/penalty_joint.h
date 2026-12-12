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

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        PenaltyJointRuntime(torch::Device p_device, std::shared_ptr<const PenaltyJointDefinition> p_definition)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition))
        {
            TORCH_CHECK(this->m_load_def, "Missing PenaltyJoint definition.");
        }

        /// Activates translations and rotations at both ends so the joint can evaluate relative motion.
        ///
        /// @param[in] p_runtime Assembly snapshot with assigned full-coordinate ranges.
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const override;

        /// Caches both endpoint positions and the full force and tangent indices common to penalty joints.
        ///
        /// @param[in] p_runtime Assembly containing the two reference points.
        void prepare_geometry(const AssemblyRuntime &p_runtime) override;

        /// Computes the negative penalty energy of the constrained relative motion at the connection point.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Negative penalty energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Transfers the joint reaction at the connection point to both endpoints as forces and moments.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Generalized forces and moments at the endpoints.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Linearizes both endpoint reactions, including the change of the joint frame and moment arms.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Endpoint forces and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const PenaltyJointDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        torch::Tensor m_node1; ///< First reference position.
        torch::Tensor m_node2; ///< Second reference position.
        torch::Tensor m_indices_force; ///< Twelve global endpoint coordinates.
        torch::Tensor m_indices_tangent; ///< Global 12 by 12 tangent scatter.

        /// Expresses the relative translation and rotation of the joint in the first endpoint's frame.
        ///
        /// @param[in] p_q1 First translation and rotation.
        /// @param[in] p_q2 Second translation and rotation.
        /// @return Relative six-component motion.
        torch::Tensor _relative_motion(const torch::Tensor &p_q1, const torch::Tensor &p_q2) const;

        /// Differentiates the relative motion with respect to both reference points' twelve coordinates.
        ///
        /// @param[in] p_coordinates Both endpoint displacements.
        /// @return Relative motion, its Jacobian and its Hessian.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _motion_derivatives(
            const torch::Tensor &p_coordinates) const;

        /// Selects which components of the relative motion contribute to the penalty.
        ///
        /// @return Map from six motions to penalized components.
        virtual torch::Tensor _projector() const = 0;

        /// Maps the projected joint penalty back to the two endpoints and optionally differentiates the endpoint
        /// forces.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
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

        /// Borrows the reference point names shared by both joint types.
        ///
        /// @return Common endpoint selection of the concrete joint.
        const PenaltyJointDefinition &get_definition() const override = 0;
    };
} // namespace torchfea
