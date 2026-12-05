#pragma once
#include "model/energy_block.h"

namespace torchfea
{
    /// Pressure potential integrated over a mapped quadrilateral or quadratic triangle.
    class IsoparametricPressure final : public EnergyBlock
    {
        Tensor m_mapping, m_weights;

      public:
        IsoparametricPressure(int p_width, const std::vector<int32_t> &p_indices, at::Device p_device = at::kCPU);
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };
} // namespace torchfea
