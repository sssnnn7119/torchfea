#include "model/elements/materials/yeoh.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;

    Yeoh::Yeoh(std::variant<double, torch::Tensor> p_c1, std::variant<double, torch::Tensor> p_c2,
               std::variant<double, torch::Tensor> p_c3, std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_c1 = InvariantHyperelastic::_as_parameter(p_c1);
        this->m_c2 = InvariantHyperelastic::_as_parameter(p_c2);
        this->m_c3 = InvariantHyperelastic::_as_parameter(p_c3);
        this->m_kappa = InvariantHyperelastic::_as_parameter(p_kappa);
    }

    std::array<torch::Tensor, 10> Yeoh::_energy_derivatives(const torch::Tensor &p_I1bar,
                                                            const torch::Tensor &p_I2bar,
                                                            const torch::Tensor &p_J) const
    {
        const auto c1 =
            InvariantHyperelastic::_parameter_field(this->m_c1, p_I1bar.index({Ellipsis, None, None}));
        const auto c2 =
            InvariantHyperelastic::_parameter_field(this->m_c2, p_I1bar.index({Ellipsis, None, None}));
        const auto c3 =
            InvariantHyperelastic::_parameter_field(this->m_c3, p_I1bar.index({Ellipsis, None, None}));
        const auto kappa =
            InvariantHyperelastic::_parameter_field(this->m_kappa, p_I1bar.index({Ellipsis, None, None}));
        const auto x = p_I1bar - 3.0;
        const auto zero = torch::zeros_like(p_I1bar);
        return {c1 * x + c2 * torch::pow(x, 2) + c3 * torch::pow(x, 3) + 0.5 * kappa * torch::pow(p_J - 1.0, 2),
                c1 + 2.0 * c2 * x + 3.0 * c3 * torch::pow(x, 2),
                zero,
                kappa * (p_J - 1.0),
                2.0 * c2 + 6.0 * c3 * x,
                zero,
                zero,
                zero,
                zero,
                kappa};
    }
    void Yeoh::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->InvariantHyperelastic::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_c1);
        p_graph.detach(this->m_c2);
        p_graph.detach(this->m_c3);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
