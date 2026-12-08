#include "model/loads/spherical_joint.h"

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;
    torch::Tensor SphericalJoint::_constrained_motion(const torch::Tensor &p_motion) const
    {
        return p_motion.index({Slice(None, 3)});
    }
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SphericalJoint::_constrain_derivatives(
        const torch::Tensor &p_motion, const torch::Tensor &p_jacobian, const torch::Tensor &p_hessian) const
    {
        return {p_motion.index({Slice(None, 3)}), p_jacobian.index({Slice(None, 3)}),
                p_hessian.index({Slice(None, 3)})};
    }
} // namespace torchfea
