#pragma once
#include <string>
#include <ATen/ATen.h>
#include <span>
namespace torchfea
{
    enum class LoadKind
    {
        pressure,
        body_force,
        concentrated_force,
        moment
    };
    struct Load
    {
        LoadKind m_kind;
        std::string m_instance, m_set, m_name;
        at::Tensor m_parameters;
        /// Borrows the contiguous CPU parameters for numerical assembly or archive output.
        std::span<const double> values() const
        {
            TORCH_CHECK(m_parameters.device().is_cpu() && m_parameters.is_contiguous(),
                        "Numerical load parameters must be contiguous CPU tensors");
            return {m_parameters.const_data_ptr<double>(), static_cast<size_t>(m_parameters.numel())};
        }
        int m_reference = -1;
    };
} // namespace torchfea
