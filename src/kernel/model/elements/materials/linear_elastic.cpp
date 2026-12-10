#include "model/elements/materials/linear_elastic.h"

namespace torchfea
{
    namespace
    {
        std::pair<torch::Tensor, torch::Tensor> lame(const LinearElasticParameters &p_values,
                                                     const torch::Tensor &p_F)
        {
            TORCH_CHECK(p_values.m_E.is_floating_point() && p_values.m_nu.is_floating_point(),
                        "Elastic constants must be floating tensors.");
            const auto E = p_values.m_E.to(p_F);
            const auto nu = p_values.m_nu.to(p_F);
            return {E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))};
        }
    }  // namespace
    std::shared_ptr<const MaterialsBase> LinearElastic::build_runtime() const
    {
        const auto &values = this->get_parameters();
        return std::make_shared<LinearElastic>(
            this->get_definition(), LinearElasticParameters(values.m_E.clone(), values.m_nu.clone()));
    }
    torch::Tensor LinearElastic::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto [lambda, mu] = lame(this->get_parameters(), p_F);
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - torch::eye(3, p_F.options())) * .5;
        const auto trace = strain.diagonal(0, -2, -1).sum(-1);
        return .5 * lambda * trace.square() + mu * strain.square().sum({-2, -1});
    }
    std::pair<torch::Tensor, torch::Tensor> LinearElastic::material_Constitutive_C3(
        const torch::Tensor &p_F, const bool p_tangent) const
    {
        const auto [lambda, mu] = lame(this->get_parameters(), p_F);
        const auto I = torch::eye(3, p_F.options());
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - I) * .5;
        const auto S = (lambda * strain.diagonal(0, -2, -1).sum(-1)).unsqueeze(-1).unsqueeze(-1) * I +
                       (2 * mu).unsqueeze(-1).unsqueeze(-1) * strain;
        const auto P = p_F.matmul(S);
        if (!p_tangent)
            return {P, {}};
        const auto b = p_F.matmul(p_F.transpose(-2, -1));
        const auto expand = [](const torch::Tensor &p_x)
        {
            return p_x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1);
        };
        return {P,
                torch::einsum("ik,...lj->...ijkl", {I, S}) +
                    expand(lambda) * torch::einsum("...ij,...kl->...ijkl", {p_F, p_F}) +
                    expand(mu) * (torch::einsum("...il,...kj->...ijkl", {p_F, p_F}) +
                                  torch::einsum("...ik,jl->...ijkl", {b, I}))};
    }
}  // namespace torchfea
