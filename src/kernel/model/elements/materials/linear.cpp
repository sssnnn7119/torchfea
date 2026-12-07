#include "model/elements/materials/linear.h"

namespace torchfea
{
    LinearElastic::LinearElastic(const Tensor &p_first, const Tensor &p_second, Parameters p_parameters,
                                 bool p_cell_parameters)
        : Materials_Base({p_first, p_second}, p_cell_parameters), m_parameterization(p_parameters)
    {
    }

    MaterialResponse LinearElastic::evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                                   bool p_derivatives, bool p_tangent) const
    {
        TORCH_CHECK_VALUE(p_gradient.dim() == 4 && p_gradient.size(2) == 3 && p_gradient.size(3) == 3,
                          "Expected deformation gradients [gauss, element, 3, 3]");
        const auto [first, second] = m_parameterization == Parameters::lame
                                         ? std::tuple{p_parameters[0], p_parameters[1]}
                                         : lame_parameters(p_parameters[0], p_parameters[1]);
        return response_kernel(p_gradient.transpose(-1, -2).reshape({-1, 3, 3}),
                               parameter_field(first, p_gradient).reshape({-1}),
                               parameter_field(second, p_gradient).reshape({-1}), p_derivatives, p_tangent);
    }

    Tensor LinearElastic::strain_energy_density_C3(const Tensor &p_gradient) const
    {
        return evaluate_field(p_gradient, m_parameters, false, false)
            .m_energy_density.view({p_gradient.size(0), p_gradient.size(1)});
    }

    std::tuple<Tensor, Tensor> LinearElastic::material_Constitutive_C3(const Tensor &p_gradient) const
    {
        const auto response = evaluate_field(p_gradient, m_parameters, true, true);
        return {response.m_stress.reshape_as(p_gradient),
                response.m_elasticity.transpose(-2, -1)
                    .reshape({p_gradient.size(0), p_gradient.size(1), 3, 3, 3, 3})
                    .contiguous()};
    }

    std::tuple<Tensor, Tensor> LinearElastic::lame_parameters(const Tensor &p_young, const Tensor &p_poisson)
    {
        return {p_young * p_poisson / ((1 + p_poisson) * (1 - 2 * p_poisson)),
                p_young / (2 * (1 + p_poisson))};
    }

    MaterialResponse LinearElastic::response_kernel(const Tensor &p_gradient, const Tensor &p_lambda,
                                                    const Tensor &p_mu, bool p_derivatives, bool p_tangent)
    {
        const auto identity = at::eye(3, p_gradient.options());
        const auto strain = (p_gradient.bmm(p_gradient.transpose(1, 2)) - identity) / 2;
        const auto trace = strain.diagonal(0, 1, 2).sum(1);
        MaterialResponse response;
        response.m_energy_density = p_lambda * trace.square() / 2 + p_mu * strain.square().sum({1, 2});
        if (!p_derivatives)
            return response;
        const auto mu = p_mu.view({-1, 1, 1});
        const auto second_piola = (p_lambda * trace).view({-1, 1, 1}) * identity + 2 * mu * strain;
        response.m_stress = second_piola.bmm(p_gradient);
        if (p_tangent)
        {
            const auto left_cauchy_green = p_gradient.transpose(1, 2).bmm(p_gradient);
            response.m_elasticity =
                at::einsum("eab,ij->eaibj", {second_piola, identity}) +
                at::einsum("eai,ebj->eaibj", {p_lambda.view({-1, 1, 1}) * p_gradient, p_gradient}) +
                at::einsum("eaj,ebi->eaibj", {mu * p_gradient, p_gradient}) +
                at::einsum("ab,eij->eaibj", {identity, mu * left_cauchy_green});
        }
        return response;
    }
} // namespace torchfea
