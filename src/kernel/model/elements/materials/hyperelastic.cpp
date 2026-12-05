#include "model/elements/materials/hyperelastic.h"

namespace torchfea
{
    MaterialResponse neo_hookean_response(const Tensor &p_gradient, const Tensor &p_mu,
                                          const Tensor &p_kappa, bool p_derivatives, bool p_tangent)
    {
        const auto first = p_gradient.select(1, 0);
        const auto second = p_gradient.select(1, 1);
        const auto third = p_gradient.select(1, 2);
        const auto first_cofactor = at::cross(second, third, 1);
        const auto jacobian = (first * first_cofactor).sum(1);
        const auto isochoric_scale = jacobian.pow(-2.0 / 3);
        const auto trace = p_gradient.square().sum({1, 2}) * isochoric_scale;
        MaterialResponse response;
        response.m_energy_density = (p_mu * (trace - 3) + p_kappa * (jacobian - 1).square()) / 2;
        if (p_derivatives)
        {
            // The native gradient stores reference directions in rows (the transpose of Python F).
            const auto inverse_transpose =
                at::stack({first_cofactor, at::cross(third, first, 1), at::cross(first, second, 1)}, 1) /
                jacobian.view({-1, 1, 1});
            const auto shear = (p_mu * isochoric_scale).view({-1, 1, 1});
            const auto pressure = (p_kappa * jacobian * (jacobian - 1) - p_mu * trace / 3).view({-1, 1, 1});
            const auto bulk = (p_kappa * jacobian * (2 * jacobian - 1) + (2.0 / 9) * p_mu * trace)
                                  .view({-1, 1, 1});
            response.m_stress = shear * p_gradient + pressure * inverse_transpose;
            if (!p_tangent)
            {
                return response;
            }
            const auto coupling = (-2.0 / 3) * shear * p_gradient;
            response.m_elasticity = at::einsum("eij,ekl->eijkl",
                                               {bulk * inverse_transpose + coupling, inverse_transpose}).contiguous();
            response.m_elasticity += at::einsum("eij,ekl->eijkl", {inverse_transpose, coupling});
            response.m_elasticity -= at::einsum("eil,ekj->eijkl", {pressure * inverse_transpose, inverse_transpose});
            // dF_ij/dF_kl is the identity on the nine gradient components.
            response.m_elasticity.view({-1, 9, 9}).diagonal(0, 1, 2).add_(shear.view({-1, 1}));
        }
        return response;
    }
} // namespace torchfea
