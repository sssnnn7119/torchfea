#include "model/loads/single_dof_joint.h"

namespace torchfea
{
    SingleDoFJoint::SingleDoFJoint(std::string p_rp_name1, std::string p_rp_name2,
                                   const torch::Tensor &p_connection_point,
                                   const torch::Tensor &p_free_direction, const double p_k)
        : PenaltyJoint(std::move(p_rp_name1), std::move(p_rp_name2), p_connection_point, p_k)
    {
        const auto direction = p_free_direction.to(this->m_parameters.options());
        if (direction.sizes() != at::IntArrayRef{6} || !direction.isfinite().all().item<bool>() ||
            torch::linalg_vector_norm(direction).item<double>() == 0.)
        {
            throw std::invalid_argument("free_direction must be a nonzero finite six-vector.");
        }
        this->m_parameters = torch::cat({this->m_parameters, direction.clone()});
    }
    torch::Tensor SingleDoFJoint::get_free_direction() const
    {
        return this->m_parameters.slice(0, 4, 10);
    }
    void SingleDoFJoint::set_free_direction(const torch::Tensor &p_value)
    {
        const auto direction = p_value.to(this->m_parameters.options());
        if (direction.sizes() != at::IntArrayRef{6} || !direction.isfinite().all().item<bool>() ||
            torch::linalg_vector_norm(direction).item<double>() == 0.)
        {
            throw std::invalid_argument("free_direction must be a nonzero finite six-vector.");
        }
        this->m_parameters.slice(0, 4, 10).copy_(direction);
    }
    torch::Tensor SingleDoFJoint::_constrained_motion(const torch::Tensor &p_motion) const
    {
        const auto direction = this->get_free_direction().to(p_motion.options());
        return p_motion - direction * (p_motion.matmul(direction) / direction.matmul(direction));
    }
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SingleDoFJoint::_constrain_derivatives(
        const torch::Tensor &p_motion, const torch::Tensor &p_jacobian, const torch::Tensor &p_hessian) const
    {
        const auto direction = this->get_free_direction().to(p_motion.options());
        const auto projector = torch::eye(6, p_motion.options()) -
                               torch::outer(direction, direction) / direction.matmul(direction);
        return {projector.matmul(p_motion), projector.matmul(p_jacobian),
                torch::einsum("ab,bij->aij", {projector, p_hessian})};
    }
} // namespace torchfea
