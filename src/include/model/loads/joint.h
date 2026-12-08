#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Applies a penalty to relative translation and rotation between reference points.
    class _PenaltyJoint : public BaseLoad
    {
      public:
        /// Checks that the two reference points belong to the same assembly.
        /// @param[in] p_part Placed mesh.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the translational and rotational DOFs of both endpoints.
        /// @param[in] p_part Placed mesh defining the nodal prefix of RGC.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Captures the endpoint positions and redundant coordinate indices.
        /// @param[in] p_assembly Analysis providing the reference points and the RGC layout.
        void initialize(const Assembly &p_assembly) override;
        /// Collects the persistent geometry and parameters of this joint.
        /// @return Joint fields keyed by name.
        Fields _serialize() const override;

      protected:
        /// Stores the reference points, initial anchor and penalty properties.
        /// @param[in] p_reference_index First reference point in assembly order.
        /// @param[in] p_second_reference_index Second reference point in assembly order.
        /// @param[in] p_parameters Penalty stiffness and initial anchor, followed by any free direction.
        _PenaltyJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters);
        /// Returns the components of relative motion constrained by the joint.
        /// @param[in] p_motion Relative translations and rotations in the first endpoint frame.
        /// @return Penalized components.
        virtual Tensor _constrained_motion(const Tensor &p_motion) const = 0;
        /// Applies the joint projection to the motion and both of its derivatives.
        /// @param[in] p_motion Relative translation and rotation.
        /// @param[in] p_jacobian First derivative with respect to the endpoint coordinates.
        /// @param[in] p_hessian Second derivative with respect to the endpoint coordinates.
        /// @return Constrained components, Jacobian and Hessian.
        virtual std::tuple<Tensor, Tensor, Tensor> _constrain_derivatives(
            const Tensor &p_motion, const Tensor &p_jacobian, const Tensor &p_hessian) const = 0;

      private:
        int m_reference; ///< First reference point in assembly order.
        int m_second_reference; ///< Second reference point in assembly order.
        int64_t m_rp_index1 = -1; ///< First endpoint's redundant coordinate block.
        int64_t m_rp_index2 = -1; ///< Second endpoint's redundant coordinate block.
        Tensor m_node1; ///< First endpoint's reference position.
        Tensor m_node2; ///< Second endpoint's reference position.

        /// Selects the two current reference-point fields from the full RGC list.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Concatenated reference-point coordinates.
        Tensor _coordinates(at::TensorList p_RGC) const;
        /// Returns the relative motion in the first reference point's local frame.
        /// @param[in] p_q1 The first point's translations and rotation vector.
        /// @param[in] p_q2 The second point's translations and rotation vector.
        /// @return Relative translation and principal rotation vector.
        Tensor _relative_motion(const Tensor &p_q1, const Tensor &p_q2) const;
        /// Computes the motion and its two derivatives analytically.
        /// @param[in] p_coordinates Concatenated reference-point fields [q1, q2].
        /// @return Motion, its six-by-twelve Jacobian and its Hessian.
        std::tuple<Tensor, Tensor, Tensor> _motion_derivatives(const Tensor &p_coordinates) const;
        /// Computes the stored penalty energy for the current configuration.
        /// @param[in] p_coordinates Concatenated reference-point fields [q1, q2].
        /// @return Scalar elastic energy.
        Tensor _energy(const Tensor &p_coordinates) const;

        /// Computes the force and tangent from the constrained motion derivatives.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Force indices and values, followed by optional COO tangent indices and values.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
        /// Returns the negative of the stored penalty energy for the current state.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scalar contribution as load work.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;
    };

    /// Allows relative motion along a single six-dimensional direction.
    class SingleDoFJoint final : public _PenaltyJoint
    {
      public:
        /// Stores the endpoints, anchor, penalty and nonzero free direction.
        /// @param[in] p_reference_index First reference point in assembly order.
        /// @param[in] p_second_reference_index Second reference point in assembly order.
        /// @param[in] p_parameters Stiffness, initial anchor and six free-direction components.
        SingleDoFJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters);
        /// Identifies the load at the archive and C interfaces.
        /// @return Load kind of the single-DOF joint.
        LoadKind kind() const override { return LoadKind::single_dof_joint; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<SingleDoFJoint>(*this); }

      private:
        /// Projects motion onto the complement of the free direction.
        /// @param[in] p_motion Relative translations and rotations.
        /// @return Penalized motion.
        Tensor _constrained_motion(const Tensor &p_motion) const override;
        /// Projects motion and its coordinate derivatives onto the constrained space.
        /// @param[in] p_motion Relative translations and rotations.
        /// @param[in] p_jacobian First derivative of the motion.
        /// @param[in] p_hessian Second derivative of the motion.
        /// @return Penalized motion, Jacobian and Hessian.
        std::tuple<Tensor, Tensor, Tensor> _constrain_derivatives(
            const Tensor &p_motion, const Tensor &p_jacobian, const Tensor &p_hessian) const override;
    };

    /// Allows relative rotation and penalizes separation of the anchor points.
    class SphericalJoint final : public _PenaltyJoint
    {
      public:
        /// Stores the endpoints, anchor and penalty stiffness.
        /// @param[in] p_reference_index First reference point in assembly order.
        /// @param[in] p_second_reference_index Second reference point in assembly order.
        /// @param[in] p_parameters Stiffness and initial anchor coordinates.
        SphericalJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters);
        /// Identifies the load at the archive and C interfaces.
        /// @return Load kind of the spherical joint.
        LoadKind kind() const override { return LoadKind::spherical_joint; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<SphericalJoint>(*this); }

      private:
        /// Selects the translational part of the motion.
        /// @param[in] p_motion Relative translations and rotations.
        /// @return Penalized translation.
        Tensor _constrained_motion(const Tensor &p_motion) const override;
        /// Selects the translational motion and both of its derivatives.
        /// @param[in] p_motion Relative translations and rotations.
        /// @param[in] p_jacobian First derivative of the motion.
        /// @param[in] p_hessian Second derivative of the motion.
        /// @return Penalized translation, Jacobian and Hessian.
        std::tuple<Tensor, Tensor, Tensor> _constrain_derivatives(
            const Tensor &p_motion, const Tensor &p_jacobian, const Tensor &p_hessian) const override;
    };
} // namespace torchfea
