#pragma once
#include "model/cell_response.h"
namespace torchfea
{
    class EnergyBlock
    {
      public:
        Tensor m_nodes;
        /// Evaluates energy and, when requested, its analytic nodal derivatives.
        ///
        /// @param[in] p_positions Deformed positions for this batch [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests residual and tangent in node-major order.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Per-cell contributions before load scaling and global assembly.
        virtual CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                      bool p_derivatives, bool p_tangent = true) const = 0;
        /// Releases the owned cell data.
        virtual ~EnergyBlock() = default;
    };
} // namespace torchfea
