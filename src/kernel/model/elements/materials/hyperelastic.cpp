#include "model/elements/materials/hyperelastic.h"

namespace torchfea
{
    NeoHookean::NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters)
        : NeoHookean(p_mu, p_kappa, p_cell_parameters, false)
    {
    }

    NeoHookean::NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters,
                           bool p_logarithmic)
        : BaseMaterial({p_mu, p_kappa}, p_cell_parameters), m_logarithmic(p_logarithmic)
    {
    }

    NeoHookeanLnJ::NeoHookeanLnJ(const Tensor &p_mu, const Tensor &p_kappa)
        : NeoHookean(p_mu, p_kappa, false, true)
    {
    }

    Tensor NeoHookean::strain_energy_density(const Tensor &p_gradient) const
    {
        return energy_kernel(p_gradient, m_parameters[0], m_parameters[1], m_logarithmic);
    }

    std::tuple<Tensor, Tensor> NeoHookean::constitutive(const Tensor &p_gradient,
                                                        const std::optional<Tensor> &p_determinant,
                                                        const std::optional<Tensor> &p_isochoric_scale,
                                                        const std::optional<Tensor> &p_inverse,
                                                        const std::optional<Tensor> &p_first_invariant) const
    {
        return constitutive_kernel(p_gradient, m_parameters[0], m_parameters[1], m_logarithmic, p_determinant,
                                   p_isochoric_scale, p_inverse, p_first_invariant);
    }

    MaterialResponse NeoHookean::evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                                bool p_derivatives, bool p_tangent) const
    {
        if (!m_logarithmic)
            return quadratic_response(p_gradient.transpose(-1, -2).reshape({-1, 3, 3}),
                                      p_parameters[0].reshape({-1}), p_parameters[1].reshape({-1}),
                                      p_derivatives, p_tangent);
        MaterialResponse response;
        response.m_energy_density = energy_kernel(p_gradient, p_parameters[0], p_parameters[1], true);
        if (p_derivatives)
        {
            auto [stress, tangent] = constitutive_kernel(p_gradient, p_parameters[0], p_parameters[1], true);
            response.m_stress = std::move(stress);
            if (p_tangent)
                response.m_elasticity = tangent.transpose(-2, -1).contiguous();
        }
        return response;
    }

    MaterialResponse NeoHookean::quadratic_response(const Tensor &p_gradient, const Tensor &p_mu,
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
            const auto bulk =
                (p_kappa * jacobian * (2 * jacobian - 1) + (2.0 / 9) * p_mu * trace).view({-1, 1, 1});
            response.m_stress = shear * p_gradient + pressure * inverse_transpose;
            if (!p_tangent)
            {
                return response;
            }
            const auto coupling = (-2.0 / 3) * shear * p_gradient;
            response.m_elasticity =
                at::einsum("eij,ekl->eijkl", {bulk * inverse_transpose + coupling, inverse_transpose})
                    .contiguous();
            response.m_elasticity += at::einsum("eij,ekl->eijkl", {inverse_transpose, coupling});
            response.m_elasticity -=
                at::einsum("eil,ekj->eijkl", {pressure * inverse_transpose, inverse_transpose});
            // dF_ij/dF_kl is the identity on the nine gradient components.
            response.m_elasticity.view({-1, 9, 9}).diagonal(0, 1, 2).add_(shear.view({-1, 1}));
        }
        return response;
    }
    Tensor NeoHookean::energy_kernel(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                     bool p_logarithmic)
    {
        const auto J = p_gradient.det();
        const auto I1 = p_gradient.square().sum({-1, -2}) * J.pow(-2. / 3);
        const auto volume = p_logarithmic ? J.log() : J - 1;
        return p_mu / 2 * (I1 - 3) + p_kappa / 2 * volume.square();
    }

    std::tuple<Tensor, Tensor> NeoHookean::constitutive_kernel(const Tensor &p_gradient, const Tensor &p_mu,
                                                               const Tensor &p_kappa, bool p_logarithmic,
                                                               const std::optional<Tensor> &p_determinant,
                                                               const std::optional<Tensor> &p_isochoric_scale,
                                                               const std::optional<Tensor> &p_inverse,
                                                               const std::optional<Tensor> &p_first_invariant)
    {
        auto extend = [](const Tensor &value) { return value.unsqueeze(-1).unsqueeze(-1); };
        TORCH_CHECK_VALUE(!p_determinant || (p_isochoric_scale && p_inverse && p_first_invariant),
                          "Precomputed J requires Jneg, invF and I1");
        const auto J = extend(p_determinant ? *p_determinant : p_gradient.det());
        const auto Jneg = p_determinant ? extend(*p_isochoric_scale) : J.pow(-2. / 3);
        const auto invF = p_determinant ? *p_inverse : p_gradient.inverse();
        const auto I1 =
            p_determinant ? extend(*p_first_invariant) : extend(p_gradient.square().sum({-1, -2})) * Jneg;
        const auto shear = p_mu.numel() == 1 ? p_mu.reshape({1, 1, 1, 1}) : extend(p_mu);
        const auto bulk = p_mu.numel() == 1 ? p_kappa.reshape({1, 1, 1, 1}) : extend(p_kappa);
        const auto scaled = shear * Jneg;
        const auto deviatoric = scaled * p_gradient.transpose(-1, -2);
        const auto trace_term = shear * I1 * invF;
        const auto volume = p_logarithmic ? bulk * J.log() * invF : bulk * J * (J - 1) * invF;
        const auto volume_derivative = p_logarithmic ? bulk * invF : bulk * J * (2 * J - 1) * invF;
        auto tangent = at::einsum("geij,gelk->geijkl",
                                  {-2. / 3 * deviatoric + volume_derivative + 2. / 9 * trace_term, invF}) +
                       at::einsum("geij,gekl->geijkl", {-2. / 3 * scaled * invF, p_gradient}) +
                       at::einsum("geik,gelj->geijkl", {trace_term / 3 - volume, invF});
        const auto eye = at::eye(3, p_gradient.options());
        tangent = tangent + scaled.unsqueeze(-1).unsqueeze(-1) * at::einsum("il,jk->ijkl", {eye, eye});
        return {deviatoric - trace_term / 3 + volume, tangent};
    }

} // namespace torchfea
