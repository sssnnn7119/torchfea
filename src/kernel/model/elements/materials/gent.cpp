#include "model/elements/materials/gent.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;

    Gent::Gent(std::variant<double, torch::Tensor> p_mu, std::variant<double, torch::Tensor> p_Jm,
               std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_mu = InvariantHyperelastic::_as_parameter(p_mu);
        this->m_Jm = InvariantHyperelastic::_as_parameter(p_Jm);
        this->m_kappa = InvariantHyperelastic::_as_parameter(p_kappa);
    }

    std::array<torch::Tensor, 10> Gent::_energy_derivatives(const torch::Tensor &p_I1bar,
                                                            const torch::Tensor &p_I2bar,
                                                            const torch::Tensor &p_J) const
    {
        const auto mu =
            InvariantHyperelastic::_parameter_field(this->m_mu, p_I1bar.index({Ellipsis, None, None}));
        const auto Jm =
            InvariantHyperelastic::_parameter_field(this->m_Jm, p_I1bar.index({Ellipsis, None, None}));
        const auto kappa =
            InvariantHyperelastic::_parameter_field(this->m_kappa, p_I1bar.index({Ellipsis, None, None}));
        const auto x = p_I1bar - 3.0;
        const auto remaining = 1.0 - x / Jm;
        const auto zero = torch::zeros_like(p_I1bar);
        return {-0.5 * mu * Jm * torch::log(remaining) + 0.5 * kappa * torch::pow(p_J - 1.0, 2),
                0.5 * mu / remaining,
                zero,
                kappa * (p_J - 1.0),
                0.5 * mu / (Jm * torch::pow(remaining, 2)),
                zero,
                zero,
                zero,
                zero,
                kappa};
    }
    void Gent::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->InvariantHyperelastic::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_mu);
        p_graph.detach(this->m_Jm);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
