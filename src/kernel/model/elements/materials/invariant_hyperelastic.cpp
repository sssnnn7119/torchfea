#include "model/elements/materials/invariant_hyperelastic.h"

#include <stdexcept>

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;
    using torch::indexing::Slice;

    torch::Tensor InvariantHyperelastic::_as_parameter(std::variant<double, torch::Tensor> p_value)
    {
        if (std::holds_alternative<torch::Tensor>(p_value))
        {
            return std::get<torch::Tensor>(p_value);
        }
        return torch::tensor({std::get<double>(p_value)}, c10::get_default_dtype_as_scalartype());
    }

    torch::Tensor InvariantHyperelastic::_parameter_field(torch::Tensor p_value, const torch::Tensor &p_F)
    {
        p_value = p_value.to(p_F.device(), p_F.scalar_type());
        const auto g = p_F.size(0);
        const auto e = p_F.size(1);
        if (p_value.dim() == 0 || p_value.numel() == 1)
        {
            return p_value.reshape({1, 1}).expand({g, e});
        }
        if (p_value.dim() == 1)
        {
            if (p_value.size(0) == g)
            {
                return p_value.reshape({g, 1}).expand({g, e});
            }
            if (p_value.size(0) == e)
            {
                return p_value.reshape({1, e}).expand({g, e});
            }
        }
        if (p_value.sizes() == at::IntArrayRef{g, e})
        {
            return p_value;
        }
        throw std::invalid_argument(
            c10::str("Cannot broadcast parameter with shape ", p_value.sizes(), " to [", g, ", ", e, "]"));
    }

    std::array<torch::Tensor, 10> InvariantHyperelastic::_energy_derivatives(const torch::Tensor &p_I1bar,
                                                                             const torch::Tensor &p_I2bar,
                                                                             const torch::Tensor &p_J) const
    {
        throw std::logic_error("Invariant energy derivatives are undefined for this model");
    }

    torch::Tensor InvariantHyperelastic::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        return this->strain_energy_density_C3(p_F, {}, {});
    }

    torch::Tensor InvariantHyperelastic::strain_energy_density_C3(const torch::Tensor &p_F,
                                                                  const torch::Tensor &p_I1,
                                                                  torch::Tensor p_J) const
    {
        if (!p_J.defined())
        {
            p_J = p_F.det();
        }

        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);
        const auto trace_C = torch::diagonal(C, 0, -2, -1).sum(-1);
        const auto I2_C = 0.5 * (torch::pow(trace_C, 2) - torch::einsum("...ij,...ji->...", {C, C}));
        const auto I1bar = trace_C * torch::pow(p_J, -2 / 3.0);
        const auto I2bar = I2_C * torch::pow(p_J, -4 / 3.0);
        return this->_energy_derivatives(I1bar, I2bar, p_J)[0];
    }

    std::pair<torch::Tensor, torch::Tensor> InvariantHyperelastic::material_Constitutive_C3(
        const torch::Tensor &p_F, torch::Tensor p_J, torch::Tensor p_Jneg, torch::Tensor p_invF,
        torch::Tensor p_I1) const
    {
        if (!p_J.defined())
        {
            p_J = p_F.det();
        }
        if (!p_invF.defined())
        {
            p_invF = p_F.inverse();
        }

        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);
        const auto Cinv = torch::matmul(p_invF, p_invF.transpose(-1, -2));
        const auto trace_C = torch::diagonal(C, 0, -2, -1).sum(-1);
        const auto I2_C = 0.5 * (torch::pow(trace_C, 2) - torch::einsum("...ij,...ji->...", {C, C}));
        const auto q = torch::pow(p_J, -2 / 3.0);
        const auto q2 = torch::pow(q, 2);
        const auto I1bar = trace_C * q;
        const auto I2bar = I2_C * q2;

        const auto [W, W1, W2, WJ, W11, W12, W22, W1J, W2J, WJJ] = this->_energy_derivatives(I1bar, I2bar, p_J);

        const auto eye = torch::eye(3, p_F.options());
        const auto eye22 = eye.reshape({1, 1, 3, 3});

        // Derivatives of the three scalar invariants with respect to C.
        const auto I1_C =
            q.index({Ellipsis, None, None}) * (eye22 - trace_C.index({Ellipsis, None, None}) * Cinv / 3.0);
        const auto I2_C_tensor =
            q2.index({Ellipsis, None, None}) * (trace_C.index({Ellipsis, None, None}) * eye22 - C -
                                                2.0 * I2_C.index({Ellipsis, None, None}) * Cinv / 3.0);
        const auto J_C = 0.5 * p_J.index({Ellipsis, None, None}) * Cinv;

        const auto A = W1.index({Ellipsis, None, None}) * I1_C +
                       W2.index({Ellipsis, None, None}) * I2_C_tensor + WJ.index({Ellipsis, None, None}) * J_C;
        const auto s = 2.0 * torch::matmul(A, p_F.transpose(-1, -2));

        // Differentiate C, J, and C^{-1} in every F_{kL} direction.
        const auto dC =
            torch::einsum("al,gekb->geklab", {eye, p_F}) + torch::einsum("geka,bl->geklab", {p_F, eye});
        const auto dJ = p_J.index({Ellipsis, None, None}) * p_invF.transpose(-1, -2);
        const auto dtrace_C = torch::diagonal(dC, 0, -2, -1).sum(-1);
        const auto dI2_C =
            torch::einsum("geab,geklab->gekl", {trace_C.index({Ellipsis, None, None}) * eye22 - C, dC});
        const auto dq = -2.0 / 3.0 * q.index({Ellipsis, None, None}) * dJ / p_J.index({Ellipsis, None, None});
        const auto dq2 = -4.0 / 3.0 * q2.index({Ellipsis, None, None}) * dJ / p_J.index({Ellipsis, None, None});
        const auto dI1bar =
            q.index({Ellipsis, None, None}) * dtrace_C + trace_C.index({Ellipsis, None, None}) * dq;
        const auto dI2bar = q2.index({Ellipsis, None, None}) * dI2_C + I2_C.index({Ellipsis, None, None}) * dq2;
        const auto dCinv = -torch::einsum("geam,geklmn,genb->geklab", {Cinv, dC, Cinv});

        // Insert the two F-derivative axes before the C-tensor axes when
        // combining a [g,e,3,3] tensor with a [g,e,k,l,3,3] derivative.
        const auto eye_kl = eye.reshape({1, 1, 1, 1, 3, 3});
        const auto Cinv_kl = Cinv.index({Ellipsis, None, None, Slice(), Slice()});

        const auto dI1_C =
            dq.index({Ellipsis, None, None}) * (eye22 - trace_C.index({Ellipsis, None, None}) * Cinv / 3.0)
                                                   .index({Ellipsis, None, None, Slice(), Slice()}) +
            q.index({Ellipsis, None, None, None, None}) *
                (-dtrace_C.index({Ellipsis, None, None}) * Cinv_kl / 3.0 -
                 trace_C.index({Ellipsis, None, None, None, None}) * dCinv / 3.0);
        const auto dI2_C_tensor =
            dq2.index({Ellipsis, None, None}) * (trace_C.index({Ellipsis, None, None}) * eye22 - C -
                                                 2.0 * I2_C.index({Ellipsis, None, None}) * Cinv / 3.0)
                                                    .index({Ellipsis, None, None, Slice(), Slice()}) +
            q2.index({Ellipsis, None, None, None, None}) *
                (dtrace_C.index({Ellipsis, None, None}) * eye_kl - dC -
                 2.0 * dI2_C.index({Ellipsis, None, None}) * Cinv_kl / 3.0 -
                 2.0 * I2_C.index({Ellipsis, None, None, None, None}) * dCinv / 3.0);
        const auto dJ_C =
            0.5 * dJ.index({Ellipsis, None, None}) * Cinv.index({Ellipsis, None, None, Slice(), Slice()}) +
            0.5 * p_J.index({Ellipsis, None, None, None, None}) * dCinv;

        const auto dW1 = W11.index({Ellipsis, None, None}) * dI1bar +
                         W12.index({Ellipsis, None, None}) * dI2bar + W1J.index({Ellipsis, None, None}) * dJ;
        const auto dW2 = W12.index({Ellipsis, None, None}) * dI1bar +
                         W22.index({Ellipsis, None, None}) * dI2bar + W2J.index({Ellipsis, None, None}) * dJ;
        const auto dWJ = W1J.index({Ellipsis, None, None}) * dI1bar +
                         W2J.index({Ellipsis, None, None}) * dI2bar + WJJ.index({Ellipsis, None, None}) * dJ;
        const auto dA =
            dW1.index({Ellipsis, None, None}) * I1_C.index({Ellipsis, None, None, Slice(), Slice()}) +
            W1.index({Ellipsis, None, None, None, None}) * dI1_C +
            dW2.index({Ellipsis, None, None}) * I2_C_tensor.index({Ellipsis, None, None, Slice(), Slice()}) +
            W2.index({Ellipsis, None, None, None, None}) * dI2_C_tensor +
            dWJ.index({Ellipsis, None, None}) * J_C.index({Ellipsis, None, None, Slice(), Slice()}) +
            WJ.index({Ellipsis, None, None, None, None}) * dJ_C;

        // dA has [g,e,k,L,A,B]. Convert d(2 A F.T)/dF to [g,e,A,i,k,L].
        auto dA_Ft = torch::einsum("geklab,geib->geklai", {dA, p_F});
        dA_Ft = dA_Ft.permute({0, 1, 4, 5, 2, 3});
        const auto direct = torch::einsum("geab,bl,ik->geaikl", {A, eye, eye});
        const auto C_tangent = 2.0 * (dA_Ft + direct);
        return {s, C_tangent};
    }
} // namespace torchfea
