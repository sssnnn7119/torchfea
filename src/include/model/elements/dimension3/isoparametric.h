#pragma once
#include "model/elements/element_block.h"
#include "model/energy_block.h"
#include "model/elements/material_region.h"

namespace torchfea
{
    /// Integrates first- and second-order continuum elements using their original Gaussian rules.
    class IsoparametricSolid final : public EnergyBlock
    {
        Tensor m_shape_gradient, m_volume, m_first_parameter, m_second_parameter;
        ElementBlock::Material m_material;
        std::optional<MaterialRegion> m_region;

      public:
        /// Prepares quadrature and reference geometry for a solid block.
        ///
        /// @param[in] p_block Element connectivity and material assignments.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @param[in] p_region Region.
        IsoparametricSolid(const ElementBlock &p_block, const Tensor &p_reference,
                           std::optional<MaterialRegion> p_region = {});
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
