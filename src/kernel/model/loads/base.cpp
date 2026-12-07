#include "model/loads/base.h"

namespace torchfea
{
    std::span<const double> BaseLoad::values() const
    {
        TORCH_CHECK(m_parameters.device().is_cpu() && m_parameters.is_contiguous(),
                    "Numerical load parameters must be contiguous CPU tensors");
        return {m_parameters.const_data_ptr<double>(), static_cast<size_t>(m_parameters.numel())};
    }

    Load BaseLoad::definition() const
    {
        Load definition{.m_kind = m_kind, .m_parameters = m_parameters};
        describe_target(definition);
        return definition;
    }

    void BaseLoad::set_parameters(Tensor p_parameters)
    {
        TORCH_CHECK_VALUE(p_parameters.dim() == 1 && p_parameters.numel() == m_parameters.numel(),
                          "Invalid working load parameters");
        m_parameters = std::move(p_parameters);
    }

    double BaseLoad::response_weight(double) const { return 1.; }

} // namespace torchfea
