#include "model/elements/materials/neo_hookean.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    using torch::indexing::Slice;

    NeoHookean::NeoHookean(std::variant<double, torch::Tensor> p_mu,
                           std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_type = 1;
        if (std::holds_alternative<double>(p_mu))
        {
            p_mu = torch::tensor({std::get<double>(p_mu)}, at::kFloat);
        }
        if (std::holds_alternative<double>(p_kappa))
        {
            p_kappa = torch::tensor({std::get<double>(p_kappa)}, at::kFloat);
        }
        this->m_mu = std::get<torch::Tensor>(p_mu);
        this->m_kappa = std::get<torch::Tensor>(p_kappa);
    }

    torch::Tensor NeoHookean::get_mu() const
    {
        return this->m_mu;
    }

    void NeoHookean::set_mu(std::variant<double, torch::Tensor> p_value)
    {
        if (std::holds_alternative<double>(p_value))
        {
            p_value = torch::tensor({std::get<double>(p_value)}, at::kFloat);
        }
        this->m_mu = std::get<torch::Tensor>(p_value);
    }

    torch::Tensor NeoHookean::get_kappa() const
    {
        return this->m_kappa;
    }

    void NeoHookean::set_kappa(std::variant<double, torch::Tensor> p_value)
    {
        if (std::holds_alternative<double>(p_value))
        {
            p_value = torch::tensor({std::get<double>(p_value)}, at::kFloat);
        }
        this->m_kappa = std::get<torch::Tensor>(p_value);
    }

    torch::Tensor NeoHookean::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto J = p_F.det();
        const auto I1 = torch::pow(p_F, 2).sum({-1, -2}) * torch::pow(J, -2 / 3.0);
        const auto W = this->get_mu() / 2 * (I1 - 3) + this->get_kappa() / 2 * torch::pow(J - 1, 2);
        return W;
    }

    std::pair<torch::Tensor, torch::Tensor> NeoHookean::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                 torch::Tensor p_J,
                                                                                 torch::Tensor p_Jneg,
                                                                                 torch::Tensor p_invF,
                                                                                 torch::Tensor p_I1) const
    {
        if (!p_J.defined())
        {
            p_invF = p_F.inverse();
            p_J = p_F.det();
            p_Jneg = torch::pow(p_J, -2 / 3.0);
            p_I1 = torch::pow(p_F, 2).sum({-1, -2}) * p_Jneg;
        }

        p_J = p_J.view({p_J.size(0), p_J.size(1), 1, 1});
        p_Jneg = p_Jneg.view({p_J.size(0), p_J.size(1), 1, 1});
        p_I1 = p_I1.view({p_J.size(0), p_J.size(1), 1, 1});

        torch::Tensor mu;
        torch::Tensor kappa;
        if (this->get_mu().dim() == 0 || this->get_mu().numel() == 1)
        {
            mu = this->get_mu().view({1, 1, 1, 1});
            kappa = this->get_kappa().view({1, 1, 1, 1});
        }
        else
        {
            mu = this->get_mu().view({this->get_mu().size(0), this->get_mu().size(1), 1, 1});
            kappa = this->get_kappa().view({this->get_kappa().size(0), this->get_kappa().size(1), 1, 1});
        }

        const auto muJneg = mu * p_Jneg;
        const auto FtMuJneg = p_F.transpose(-1, -2) * muJneg;
        const auto muI1invF = mu * p_I1 * p_invF;
        const auto kappaJinvF = kappa * p_J * p_invF;

        auto s = torch::zeros_like(p_F);
        auto C = torch::zeros({s.size(0), s.size(1), 3, 3, 3, 3}, p_F.options());

        s = FtMuJneg + (-1 / 3.0 * muI1invF + kappaJinvF * (p_J - 1));

        C = torch::einsum("geij,gelk->geijkl",
                          {-2 / 3.0 * FtMuJneg + kappaJinvF * (2 * p_J - 1) + 2 / 9.0 * muI1invF, p_invF});

        C += torch::einsum("geij,gekl->geijkl", {-2 / 3.0 * muJneg * p_invF, p_F});
        C += torch::einsum("geik,gelj->geijkl", {1 / 3.0 * muI1invF - kappaJinvF * (p_J - 1), p_invF});

        for (int m = 0; m < 3; ++m)
        {
            for (int n = 0; n < 3; ++n)
            {
                C.index({Slice(), Slice(), m, n, n, m}) += muJneg.index({Slice(), Slice(), 0, 0});
            }
        }

        return {s, C};
    }
    void NeoHookean::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->MaterialsBase::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_mu);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
