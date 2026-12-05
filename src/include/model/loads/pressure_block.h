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
        /// Constructs the pressure block from triangle connectivity.
        ///
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        explicit PressureBlock(const std::vector<int32_t> &p_indices);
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
