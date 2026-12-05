#pragma once
#include "model/energy_block.h"
namespace torchfea
{
    /// Integrates one Cartesian component of a uniform force density on a solid block.
    class BodyForceBlock final : public EnergyBlock
    {
        Tensor m_nodal_weights;
        int m_axis;

      public:
        BodyForceBlock(const std::string &p_type, const std::vector<int32_t> &p_indices,
                       const Tensor &p_reference, int p_axis);
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };
} // namespace torchfea
