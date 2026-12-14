#pragma once

#include "assembly/loads/penalty_joint.h"

#include <string>

namespace torchfea
{
    class SphericalJoint;

    /// Spherical joint with free relative rotation. Fields follow Jacobian column order.
    struct SphericalJointParameters final : PenaltyJointParameters
    {
        using Model = SphericalJoint; ///< Model accepting these targets.

        /// Sets the point and stiffness used to penalize relative translation.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_connection_point Global connection position [3].
        explicit SphericalJointParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_connection_point = {})
        {
            this->_pack({{p_k, 1}, {p_connection_point, 3}});
        }

        /// @return Independent targets without a computation graph for result snapshots.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            auto copy = std::make_shared<SphericalJointParameters>(*this);
            copy->m_values = _detach_tensor(copy->m_values);
            return copy;
        }

        /// @return Independent parameters retaining the input graph.
        SphericalJointParameters clone() const { return *this; }
    };

    /// Spherical joint with free relative rotation.
    struct SphericalJointDefinition final : PenaltyJointDefinition,
                                            std::enable_shared_from_this<SphericalJointDefinition>
    {
        using Model = SphericalJoint; ///< Model created by this definition.

        /// Links two reference points at a common center while allowing relative rotation.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SphericalJointDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// Creates the spherical joint model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of SphericalJointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SphericalJointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Spherical joint with free relative rotation.
    class SphericalJoint final : public PenaltyJoint
    {
    public:
        using Model = SphericalJoint;                ///< Concrete model.
        using Definition = SphericalJointDefinition; ///< Persistent inputs.
        using Parameters = SphericalJointParameters; ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Prepares this load for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the current work condition.
        std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                               const LoadParameters &p_target,
                                                               double p_alpha) const override;

        /// Selects the three translations at the joint center and leaves all relative rotations free.
        ///
        /// @return Projection onto constrained relative motions.
        torch::Tensor _projector() const override;

        /// Reads the spherical joint target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        std::shared_ptr<const SphericalJointDefinition> m_definition; ///< Retained topology.

        /// Retains the spherical joint selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SphericalJoint(std::shared_ptr<const SphericalJointDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        friend struct SphericalJointDefinition;
    };
} // namespace torchfea
