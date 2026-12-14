#pragma once

#include "assembly/loads/penalty_joint.h"

#include <string>

namespace torchfea
{
    class SingleDoFJoint;

    /// Joint with one free relative screw direction. Fields follow Jacobian column order.
    struct SingleDoFJointParameters final : PenaltyJointParameters
    {
        using Model = SingleDoFJoint; ///< Model accepting these targets.

        /// Specifies the penalty stiffness, joint center and free direction in six-dimensional motion space.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_connection_point Global connection position [3].
        /// @param[in] p_free_direction Nonzero local motion direction [6].
        explicit SingleDoFJointParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_connection_point = {},
                                          const torch::Tensor &p_free_direction = {})
        {
            this->_pack({{p_k, 1}, {p_connection_point, 3}, {p_free_direction, 6}});
        }

        /// @return Independent free direction vector [6].
        torch::Tensor get_free_direction() const { return this->_get_field(4, 6); }

        /// @param[in] p_free_direction New free direction.
        void set_free_direction(const torch::Tensor &p_free_direction) { this->_set_field(4, 6, p_free_direction, 10); }

        /// @return Independent targets without a computation graph for result snapshots.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            auto copy = std::make_shared<SingleDoFJointParameters>(*this);
            copy->m_values = _detach_tensor(copy->m_values);
            return copy;
        }

        /// @return Independent parameters retaining the input graph.
        SingleDoFJointParameters clone() const { return *this; }
    };

    /// Joint with one free relative screw direction.
    struct SingleDoFJointDefinition final : PenaltyJointDefinition,
                                            std::enable_shared_from_this<SingleDoFJointDefinition>
    {
        using Model = SingleDoFJoint; ///< Model created by this definition.

        /// Selects the two reference points whose relative motion has one free direction.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SingleDoFJointDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// Creates the single-DoF joint model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of SingleDoFJointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SingleDoFJointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Joint with one free relative screw direction.
    class SingleDoFJoint final : public PenaltyJoint
    {
    public:
        using Model = SingleDoFJoint;                ///< Concrete model.
        using Definition = SingleDoFJointDefinition; ///< Persistent inputs.
        using Parameters = SingleDoFJointParameters; ///< Work-condition parameters.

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

        /// Projects the six relative motion components onto the subspace orthogonal to the free direction.
        ///
        /// @return Projection onto constrained relative motions.
        torch::Tensor _projector() const override;

        /// Reads the single-DoF joint target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        std::shared_ptr<const SingleDoFJointDefinition> m_definition; ///< Retained topology.

        /// Retains the single-DoF joint selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SingleDoFJoint(std::shared_ptr<const SingleDoFJointDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        friend struct SingleDoFJointDefinition;
    };
} // namespace torchfea
