#include "model/loads/continuous_load.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    const std::variant<double, torch::Tensor> &ContinuousLoad::get_continuation_factor() const
    {
        return this->m_continuation_factor;
    }
    void ContinuousLoad::set_continuation_factor(std::variant<double, torch::Tensor> p_value)
    {
        if (const auto *value = std::get_if<torch::Tensor>(&p_value))
        {
            TORCH_CHECK(value->numel() == 1, "continuation_factor must be a scalar");
        }
        this->m_continuation_factor = std::move(p_value);
    }
    torch::Tensor ContinuousLoad::_factor_like(const torch::Tensor &p_reference) const
    {
        if (const auto *value = std::get_if<torch::Tensor>(&this->get_continuation_factor()))
        {
            return value->to(p_reference.options());
        }
        return torch::scalar_tensor(std::get<double>(this->get_continuation_factor()), p_reference.options());
    }
    std::vector<torch::Tensor> ContinuousLoad::get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                             bool p_if_onlyforce) const
    {
        const auto response = this->BaseLoad::get_stiffness(p_RGC, p_if_onlyforce);
        if (p_if_onlyforce)
        {
            const auto &force_indices = response[0];
            const auto &force_values = response[1];
            const auto factor = this->_factor_like(force_values);
            return {force_indices, force_values * factor};
        }
        const auto &force_indices = response[0];
        const auto &force_values = response[1];
        const auto &K_indices = response[2];
        const auto &K_values = response[3];
        const auto factor = this->_factor_like(force_values);
        return {force_indices, force_values * factor, K_indices, K_values * factor};
    }
    torch::Tensor ContinuousLoad::get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto energy = this->BaseLoad::get_potential_energy(p_RGC);
        return energy * this->_factor_like(energy);
    }
    void ContinuousLoad::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_continuation_factor);
    }
} // namespace torchfea
