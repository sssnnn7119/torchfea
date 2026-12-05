#pragma once
#include "model/energy_block.h"
namespace torchfea
{
    class PressureBlock final : public EnergyBlock
    {
      public:
        /// Builds pressure integration cells from the named surface.
        /// @param[in] p_faces Oriented triangle indices into the instance mesh.
        explicit PressureBlock(const std::vector<Face> &p_faces);
        explicit PressureBlock(const std::vector<int32_t> &p_indices);
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };

} // namespace torchfea
