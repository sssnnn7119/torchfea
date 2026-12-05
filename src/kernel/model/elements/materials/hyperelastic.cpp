#include "model/elements/materials/hyperelastic.h"

namespace torchfea
{
    MaterialResponse neo_hookean_response(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                          bool p_derivatives, bool p_tangent)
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
    Tensor neo_energy(const Tensor &F, const Tensor &mu, const Tensor &kappa, bool logarithmic)
    {
        const auto J = F.det();
        const auto I1 = F.square().sum({-1, -2}) * J.pow(-2. / 3);
        const auto volume = logarithmic ? J.log() : J - 1;
        return mu / 2 * (I1 - 3) + kappa / 2 * volume.square();
    }

    std::tuple<Tensor, Tensor> neo_constitutive(const Tensor &F, const Tensor &mu, const Tensor &kappa,
                                                bool logarithmic, const std::optional<Tensor> &determinant,
                                                const std::optional<Tensor> &isochoric_scale,
                                                const std::optional<Tensor> &inverse,
                                                const std::optional<Tensor> &first_invariant)
    {
        auto extend = [](const Tensor &value) { return value.unsqueeze(-1).unsqueeze(-1); };
        TORCH_CHECK_VALUE(!determinant || (isochoric_scale && inverse && first_invariant),
                          "Precomputed J requires Jneg, invF and I1");
        const auto J = extend(determinant ? *determinant : F.det());
        const auto Jneg = determinant ? extend(*isochoric_scale) : J.pow(-2. / 3);
        const auto invF = determinant ? *inverse : F.inverse();
        const auto I1 = determinant ? extend(*first_invariant) : extend(F.square().sum({-1, -2})) * Jneg;
        const auto shear = mu.numel() == 1 ? mu.reshape({1, 1, 1, 1}) : extend(mu);
        const auto bulk = mu.numel() == 1 ? kappa.reshape({1, 1, 1, 1}) : extend(kappa);
        const auto scaled = shear * Jneg;
        const auto deviatoric = scaled * F.transpose(-1, -2);
        const auto trace_term = shear * I1 * invF;
        const auto volume = logarithmic ? bulk * J.log() * invF : bulk * J * (J - 1) * invF;
        const auto volume_derivative = logarithmic ? bulk * invF : bulk * J * (2 * J - 1) * invF;
        auto tangent = at::einsum("geij,gelk->geijkl",
                                  {-2. / 3 * deviatoric + volume_derivative + 2. / 9 * trace_term, invF}) +
                       at::einsum("geij,gekl->geijkl", {-2. / 3 * scaled * invF, F}) +
                       at::einsum("geik,gelj->geijkl", {trace_term / 3 - volume, invF});
        const auto eye = at::eye(3, F.options());
        tangent = tangent + scaled.unsqueeze(-1).unsqueeze(-1) * at::einsum("il,jk->ijkl", {eye, eye});
        return {deviatoric - trace_term / 3 + volume, tangent};
    }

} // namespace torchfea
