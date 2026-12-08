#include "model/elements/materials/linear_elastic.h"

#include "detail/tensor_graph.h"

#include <stdexcept>

namespace torchfea
{
    LinearElastic::LinearElastic(std::variant<double, torch::Tensor> p_E,
                                 std::variant<double, torch::Tensor> p_nu)
    {
        this->m_type = 2;
        if (std::holds_alternative<double>(p_E))
        {
            p_E = torch::tensor({std::get<double>(p_E)}, c10::get_default_dtype_as_scalartype());
        }
        if (std::holds_alternative<double>(p_nu))
        {
            p_nu = torch::tensor({std::get<double>(p_nu)}, c10::get_default_dtype_as_scalartype());
        }
        this->m_E = std::get<torch::Tensor>(p_E);
        this->m_nu = std::get<torch::Tensor>(p_nu);
        this->m_lambda_ = this->m_E * this->m_nu / ((1 + this->m_nu) * (1 - 2 * this->m_nu));
        this->m_mu = this->m_E / (2 * (1 + this->m_nu));
    }

    torch::Tensor LinearElastic::_broadcast_param(const torch::Tensor &p_x, const torch::Tensor &p_F) const
    {
        const auto g = p_F.size(0);
        const auto e = p_F.size(1);
        if (p_x.dim() == 0 || p_x.numel() == 1)
        {
            return p_x.reshape({1, 1}).expand({g, e});
        }
        if (p_x.dim() == 1)
        {
            if (p_x.size(0) == g)
            {
                return p_x.view({g, 1}).expand({g, e});
            }
            if (p_x.size(0) == e)
            {
                return p_x.view({1, e}).expand({g, e});
            }
            throw std::invalid_argument(
                c10::str("Cannot broadcast parameter with shape ", p_x.sizes(), " to [", g, ", ", e, "]"));
        }
        if (p_x.dim() == 2 && p_x.size(0) == g && p_x.size(1) == e)
        {
            return p_x;
        }
        throw std::invalid_argument(c10::str("Unsupported parameter shape ", p_x.sizes()));
    }

    torch::Tensor LinearElastic::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        return this->strain_energy_density_C3(p_F, {}, {});
    }

    torch::Tensor LinearElastic::strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                                          const torch::Tensor &p_J) const
    {
        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);
        const auto I_tensor = torch::eye(3, p_F.options()).reshape({1, 1, 3, 3});
        const auto E = 0.5 * (C - I_tensor);

        // Trace of E: tr(E)
        const auto tr_E = torch::diagonal(E, 0, -2, -1).sum(-1);

        // Compute E^2
        const auto E_squared = torch::matmul(E, E);

        // Trace of E^2: tr(E^2)
        const auto tr_E_squared = torch::diagonal(E_squared, 0, -2, -1).sum(-1);

        // Broadcast Lamé parameters
        const auto lambda_ = this->_broadcast_param(this->m_lambda_.to(p_F.device(), p_F.scalar_type()), p_F);
        const auto mu = this->_broadcast_param(this->m_mu.to(p_F.device(), p_F.scalar_type()), p_F);

        // W = (lambda/2)(tr(E))^2 + mu*tr(E^2)
        const auto W = 0.5 * lambda_ * torch::pow(tr_E, 2) + mu * tr_E_squared;

        return W;
    }

    std::pair<torch::Tensor, torch::Tensor> LinearElastic::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                    torch::Tensor p_J,
                                                                                    torch::Tensor p_Jneg,
                                                                                    torch::Tensor p_invF,
                                                                                    torch::Tensor p_I1) const
    {
        const auto batch_size = p_F.size(0);
        const auto elem_size = p_F.size(1);

        // Right Cauchy-Green deformation tensor
        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);

        // Identity tensor
        const auto I_tensor = torch::eye(3, p_F.options()).reshape({1, 1, 3, 3});

        // Green-Lagrange strain tensor
        const auto E = 0.5 * (C - I_tensor);

        // Trace of Green-Lagrange strain tensor
        const auto tr_E = E.diagonal(0, -2, -1).sum(-1);

        // Broadcast Lamé parameters
        const auto lambda_ = this->_broadcast_param(this->m_lambda_.to(p_F.device(), p_F.scalar_type()), p_F);
        const auto mu = this->_broadcast_param(this->m_mu.to(p_F.device(), p_F.scalar_type()), p_F);

        auto lambda4 = lambda_.view({batch_size, elem_size, 1, 1});
        auto mu4 = mu.view({batch_size, elem_size, 1, 1});

        // 2nd Piola stress S = lambda tr(E) I + 2 mu E
        const auto S = lambda4 * tr_E.view({batch_size, elem_size, 1, 1}) * I_tensor + 2.0 * mu4 * E;

        // First Piola stress P = F S.  Element_3D uses reference gradients
        // with the opposite index order, so return P.T as ``s``.
        const auto P = torch::matmul(p_F, S);
        const auto stress = P.transpose(-1, -2);

        // Material tangent dS/dE.  The explicit identity products keep the
        // tensor index order visible: Cmat[A,B,C,D] = dS[A,B]/dE[C,D].
        const auto identity = torch::eye(3, p_F.options());
        lambda4 = lambda_.view({batch_size, elem_size, 1, 1, 1, 1});
        mu4 = mu.view({batch_size, elem_size, 1, 1, 1, 1});
        const auto Cmat = lambda4 * torch::einsum("ab,cd->abcd", {identity, identity}) +
                          mu4 * (torch::einsum("ac,bd->abcd", {identity, identity}) +
                                 torch::einsum("ad,bc->abcd", {identity, identity}));

        // A[i,A,k,L] = dP[i,A]/dF[k,L]
        // = delta[i,k] S[L,A]
        // + F[i,B] Cmat[B,A,L,D] F[k,D].
        const auto geometric = torch::einsum("ik,geLA->geiAkL", {identity, S});
        const auto material = torch::einsum("geiB,geBALD,gekD->geiAkL", {p_F, Cmat, p_F});
        const auto tangent_P = geometric + material;

        // Match the residual/stiffness index convention in C3base.py:
        // returned tangent[A,i,k,L] = d(P[i,A])/dF[k,L].
        const auto tangent = tangent_P.permute({0, 1, 3, 2, 4, 5}).contiguous();
        return {stress, tangent};
    }
    void LinearElastic::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Materials_Base::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_E);
        p_graph.detach(this->m_nu);
        p_graph.detach(this->m_lambda_);
        p_graph.detach(this->m_mu);
    }
} // namespace torchfea
