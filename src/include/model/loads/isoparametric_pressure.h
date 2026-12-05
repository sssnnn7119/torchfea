#pragma once
#include "model/energy_block.h"

namespace torchfea
{
    /// Pressure potential integrated over a mapped quadrilateral or quadratic triangle.
    class IsoparametricPressure final : public EnergyBlock
    {
        Tensor m_mapping, m_weights;

      public:
        /// Prepares pressure quadrature for an isoparametric face block.
        ///
        /// @param[in] p_width Width.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_device Device used for native tensor operations.
        IsoparametricPressure(int p_width, const std::vector<int32_t> &p_indices, at::Device p_device = at::kCPU);
        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_positions Current Cartesian coordinates in mesh order.
        /// @param[in] p_first_cell Offset of the first cell in the block.
        /// @param[in] p_derivatives Whether to compute the first derivative.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Potential energy and the requested derivative fields.
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };
} // namespace torchfea
