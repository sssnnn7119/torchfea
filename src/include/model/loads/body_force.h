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
        /// Prepares the volume integration cells for a body force.
        ///
        /// @param[in] p_type Type.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @param[in] p_axis Coordinate axis used for this rotation.
        BodyForceBlock(const std::string &p_type, const std::vector<int32_t> &p_indices,
                       const Tensor &p_reference, int p_axis);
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
