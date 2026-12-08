#include "model/elements/materials/arruda_boyce.h"

#include "detail/tensor_graph.h"

#include <cmath>
#include <tuple>

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;

    ArrudaBoyce::ArrudaBoyce(std::variant<double, torch::Tensor> p_mu,
                             std::variant<double, torch::Tensor> p_N,
                             std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_mu = InvariantHyperelastic::_as_parameter(p_mu);
        this->m_N = InvariantHyperelastic::_as_parameter(p_N);
        this->m_kappa = InvariantHyperelastic::_as_parameter(p_kappa);
    }

    std::array<torch::Tensor, 10> ArrudaBoyce::_energy_derivatives(const torch::Tensor &p_I1bar,
                                                                   const torch::Tensor &p_I2bar,
                                                                   const torch::Tensor &p_J) const
    {
        const auto mu =
            InvariantHyperelastic::_parameter_field(this->m_mu, p_I1bar.index({Ellipsis, None, None}));
        const auto N =
            InvariantHyperelastic::_parameter_field(this->m_N, p_I1bar.index({Ellipsis, None, None}));
        const auto kappa =
            InvariantHyperelastic::_parameter_field(this->m_kappa, p_I1bar.index({Ellipsis, None, None}));
        const auto coefficients =
            std::tuple{0.5, 1.0 / (20.0 * N), 11.0 / (1050.0 * torch::pow(N, 2)),
                       19.0 / (7000.0 * torch::pow(N, 3)), 519.0 / (673750.0 * torch::pow(N, 4))};
        const auto [c1, c2, c3, c4, c5] = coefficients;
        const auto zero = torch::zeros_like(p_I1bar);
        return {mu * (c1 * (p_I1bar - 3.0) + c2 * (torch::pow(p_I1bar, 2) - std::pow(3.0, 2)) +
                      c3 * (torch::pow(p_I1bar, 3) - std::pow(3.0, 3)) +
                      c4 * (torch::pow(p_I1bar, 4) - std::pow(3.0, 4)) +
                      c5 * (torch::pow(p_I1bar, 5) - std::pow(3.0, 5))) +
                    0.5 * kappa * torch::pow(p_J - 1.0, 2),
                mu * (c1 + 2.0 * c2 * p_I1bar + 3.0 * c3 * torch::pow(p_I1bar, 2) +
                      4.0 * c4 * torch::pow(p_I1bar, 3) + 5.0 * c5 * torch::pow(p_I1bar, 4)),
                zero,
                kappa * (p_J - 1.0),
                mu * (2.0 * c2 + 6.0 * c3 * p_I1bar + 12.0 * c4 * torch::pow(p_I1bar, 2) +
                      20.0 * c5 * torch::pow(p_I1bar, 3)),
                zero,
                zero,
                zero,
                zero,
                kappa};
    }
    void ArrudaBoyce::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->InvariantHyperelastic::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_mu);
        p_graph.detach(this->m_N);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
