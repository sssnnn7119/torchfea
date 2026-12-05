#pragma once
#include "model/energy_block.h"
#include "model/elements/element_block.h"
namespace torchfea
{
    class C3D4 final : public EnergyBlock
    {
        Tensor m_inverse, m_shape_gradient, m_volume, m_first_parameter, m_second_parameter;
        ElementBlock::Material m_material;

      public:
        /// Caches reference gradients and quadrature volumes for linear tetrahedra.
        /// @param[in] p_block Connectivity and material properties in element order.
        /// @param[in] p_reference Undeformed nodal coordinates in mesh order.
        C3D4(const ElementBlock &p_block, const Tensor &p_reference);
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
