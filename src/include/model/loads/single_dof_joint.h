#pragma once

#include "model/loads/penalty_joint.h"

namespace torchfea
{
    /// Joint allowing relative motion along one six-dimensional direction.
    class SingleDoFJoint : public PenaltyJoint
    {
    public:
        /// Constructs a joint between two reference points.
        ///
        /// @param[in] p_rp_name1 First reference point name.
        /// @param[in] p_rp_name2 Second reference point name.
        /// @param[in] p_connection_point Initial global anchor coordinates [3].
        /// @param[in] p_free_direction Allowed translation and rotation direction [6].
        /// @param[in] p_k Finite positive penalty stiffness.
        SingleDoFJoint(std::string p_rp_name1, std::string p_rp_name2,
                       const torch::Tensor &p_connection_point, const torch::Tensor &p_free_direction,
                       double p_k);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "SingleDoFJoint";
        }
        /// Reads allowed relative-motion direction.
        ///
        /// @return View of the stored allowed relative-motion direction.
        torch::Tensor free_direction() const;
        /// Updates allowed relative-motion direction.
        ///
        /// @param[in] p_value New allowed relative-motion direction.
        void free_direction(const torch::Tensor &p_value);

    private:
        /// Projects motion onto the penalized components.
        ///
        /// @param[in] p_motion Relative translation and rotation [6].
        /// @return Constrained relative motion.
        torch::Tensor _constrained_motion(const torch::Tensor &p_motion) const override;
        /// Projects the relative motion and both coordinate derivatives.
        ///
        /// @param[in] p_motion Relative translation and rotation [6].
        /// @param[in] p_jacobian Derivative of relative motion [6, 12].
        /// @param[in] p_hessian Second derivative of relative motion [6, 12, 12].
        /// @return Constrained motion, Jacobian and Hessian.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _constrain_derivatives(
            const torch::Tensor &p_motion, const torch::Tensor &p_jacobian,
            const torch::Tensor &p_hessian) const override;
    };
} // namespace torchfea
