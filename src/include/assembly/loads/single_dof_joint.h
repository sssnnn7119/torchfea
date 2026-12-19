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

        static constexpr std::string_view m_type = "SingleDoFJoint"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(10); }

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

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<SingleDoFJointParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        SingleDoFJointParameters clone() const { return *this; }
    };

    /// Joint with one free relative screw direction.
    struct SingleDoFJointDefinition final : PenaltyJointDefinition,
                                            std::enable_shared_from_this<SingleDoFJointDefinition>
    {
        using Model = SingleDoFJoint;                ///< Model created by this definition.
        using Parameters = SingleDoFJointParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Selects the two reference points whose relative motion has one free direction.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SingleDoFJointDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// @return Independent SingleDoFJointDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<SingleDoFJointDefinition>(*this);
        }

        /// Writes the fields of SingleDoFJointDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores SingleDoFJointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Joint with one free relative screw direction.
    class SingleDoFJoint final : public PenaltyJoint
    {
    public:
        using Model = SingleDoFJoint;                ///< Concrete model.
        using Definition = SingleDoFJointDefinition; ///< Persistent inputs.
        using Parameters = Definition::Parameters;   ///< Work-condition parameters.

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
