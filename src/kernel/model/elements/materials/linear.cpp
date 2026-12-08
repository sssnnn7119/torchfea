#include "model/elements/materials/linear.h"

namespace torchfea
{
    LinearElastic::LinearElastic(const Tensor &p_first, const Tensor &p_second, Parameters p_parameters,
                                 bool p_cell_parameters)
        : Materials_Base(p_cell_parameters), m_parameterization(p_parameters)
    {
        if (p_parameters == Parameters::young_poisson)
        {
            this->m_E = p_first;
            this->m_nu = p_second;
            std::tie(this->m_lambda, this->m_mu) = LinearElastic::lame_parameters(this->m_E, this->m_nu);
        }
        else
        {
            this->m_lambda = p_first;
            this->m_mu = p_second;
            this->m_E = p_second * (3 * p_first + 2 * p_second) / (p_first + p_second);
            this->m_nu = p_first / (2 * (p_first + p_second));
        }
    }

    Tensor LinearElastic::strain_energy_density_C3(const Tensor &p_F) const
    {
        return this->evaluate_field(p_F, this->_parameter_tensors(), false, false)
            .m_energy_density.view({p_F.size(0), p_F.size(1)});
    }

    std::tuple<Tensor, Tensor> LinearElastic::material_Constitutive_C3(const Tensor &p_F) const
    {
        const auto response = this->evaluate_field(p_F, this->_parameter_tensors(), true, true);
        return {response.m_stress.reshape_as(p_F),
                response.m_elasticity.transpose(-2, -1)
                    .reshape({p_F.size(0), p_F.size(1), 3, 3, 3, 3})
                    .contiguous()};
    }

    std::tuple<Tensor, Tensor> LinearElastic::lame_parameters(const Tensor &p_young, const Tensor &p_poisson)
    {
        return {p_young * p_poisson / ((1 + p_poisson) * (1 - 2 * p_poisson)),
                p_young / (2 * (1 + p_poisson))};
    }

    MaterialResponse LinearElastic::evaluate_field(const Tensor &p_F, at::TensorList p_parameters,
                                                   bool p_derivatives, bool p_tangent) const
    {
        TORCH_CHECK_VALUE(p_F.dim() == 4 && p_F.size(2) == 3 && p_F.size(3) == 3,
                          "Expected deformation gradients [gauss, element, 3, 3]");
        const auto [first, second] = this->m_parameterization == Parameters::lame
                                         ? std::tuple{p_parameters[0], p_parameters[1]}
                                         : LinearElastic::lame_parameters(p_parameters[0], p_parameters[1]);
        return LinearElastic::response_kernel(p_F.transpose(-1, -2).reshape({-1, 3, 3}),
                               Materials_Base::parameter_field(first, p_F).reshape({-1}),
                               Materials_Base::parameter_field(second, p_F).reshape({-1}), p_derivatives, p_tangent);
    }

    MaterialResponse LinearElastic::response_kernel(const Tensor &p_F, const Tensor &p_lambda,
                                                    const Tensor &p_mu, bool p_derivatives, bool p_tangent)
    {
        const auto identity = at::eye(3, p_F.options());
        const auto strain = (p_F.bmm(p_F.transpose(1, 2)) - identity) / 2;
        const auto trace = strain.diagonal(0, 1, 2).sum(1);
        MaterialResponse response;
        response.m_energy_density = p_lambda * trace.square() / 2 + p_mu * strain.square().sum({1, 2});
        if (!p_derivatives)
            return response;
        const auto mu = p_mu.view({-1, 1, 1});
        const auto second_piola = (p_lambda * trace).view({-1, 1, 1}) * identity + 2 * mu * strain;
        response.m_stress = second_piola.bmm(p_F);
        if (p_tangent)
        {
            const auto left_cauchy_green = p_F.transpose(1, 2).bmm(p_F);
            response.m_elasticity =
                at::einsum("eab,ij->eaibj", {second_piola, identity}) +
                at::einsum("eai,ebj->eaibj", {p_lambda.view({-1, 1, 1}) * p_F, p_F}) +
                at::einsum("eaj,ebi->eaibj", {mu * p_F, p_F}) +
                at::einsum("ab,eij->eaibj", {identity, mu * left_cauchy_green});
        }
        return response;
    }
} // namespace torchfea
