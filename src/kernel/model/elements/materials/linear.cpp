#include "model/elements/materials/linear.h"

namespace torchfea
{
    std::tuple<Tensor,Tensor> lame_parameters(const Tensor &p_young, const Tensor &p_poisson)
    {
        return {p_young*p_poisson/((1+p_poisson)*(1-2*p_poisson)), p_young/(2*(1+p_poisson))};
    }

    MaterialResponse linear_elastic_response(const Tensor &p_gradient, const Tensor &p_lambda,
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
