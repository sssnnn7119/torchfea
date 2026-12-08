#include "model/elements/materials/mooney_rivlin.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;

    MooneyRivlin::MooneyRivlin(std::variant<double, torch::Tensor> p_c10,
                               std::variant<double, torch::Tensor> p_c01,
                               std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_c10 = InvariantHyperelastic::_as_parameter(p_c10);
        this->m_c01 = InvariantHyperelastic::_as_parameter(p_c01);
        this->m_kappa = InvariantHyperelastic::_as_parameter(p_kappa);
    }

    std::array<torch::Tensor, 10> MooneyRivlin::_energy_derivatives(const torch::Tensor &p_I1bar,
                                                                    const torch::Tensor &p_I2bar,
                                                                    const torch::Tensor &p_J) const
    {
        const auto c10 =
            InvariantHyperelastic::_parameter_field(this->m_c10, p_I1bar.index({Ellipsis, None, None}));
        const auto c01 =
            InvariantHyperelastic::_parameter_field(this->m_c01, p_I1bar.index({Ellipsis, None, None}));
        const auto kappa =
            InvariantHyperelastic::_parameter_field(this->m_kappa, p_I1bar.index({Ellipsis, None, None}));
        const auto zero = torch::zeros_like(p_I1bar);
        return {c10 * (p_I1bar - 3.0) + c01 * (p_I2bar - 3.0) + 0.5 * kappa * torch::pow(p_J - 1.0, 2),
                c10,
                c01,
                kappa * (p_J - 1.0),
                zero,
                zero,
                zero,
                zero,
                zero,
                kappa};
    }
    void MooneyRivlin::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->InvariantHyperelastic::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_c10);
        p_graph.detach(this->m_c01);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
