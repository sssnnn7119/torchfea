#include "model/elements/materials/neo_hookean_lnj.h"

namespace torchfea
{
    using torch::indexing::Slice;

    torch::Tensor NeoHookeanLnJ::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto J = p_F.det();
        const auto I1 = torch::pow(p_F, 2).sum({-1, -2}) * torch::pow(J, -2 / 3.0);
        const auto W = this->get_mu() / 2 * (I1 - 3) + this->get_kappa() / 2 * torch::pow(torch::log(J), 2);
        return W;
    }

    std::pair<torch::Tensor, torch::Tensor> NeoHookeanLnJ::material_Constitutive_C3(const torch::Tensor &p_F,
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

        auto s = torch::zeros_like(p_F);
        auto C = torch::zeros({s.size(0), s.size(1), 3, 3, 3, 3}, p_F.options());

        s = FtMuJneg + -1 / 3.0 * muI1invF + kappa * torch::log(p_J) * p_invF;

        C = torch::einsum("geij,gelk->geijkl",
                          {-2 / 3.0 * FtMuJneg + kappa * p_invF + 2 / 9.0 * muI1invF, p_invF});

        C += torch::einsum("geij,gekl->geijkl", {-2 / 3.0 * muJneg * p_invF, p_F});
        C +=
            torch::einsum("geik,gelj->geijkl", {1 / 3.0 * muI1invF - kappa * torch::log(p_J) * p_invF, p_invF});

        for (int m = 0; m < 3; ++m)
        {
            for (int n = 0; n < 3; ++n)
            {
                C.index({Slice(), Slice(), m, n, n, m}) += muJneg.index({Slice(), Slice(), 0, 0});
            }
        }

        return {s, C};
    }
} // namespace torchfea
