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
        IsoparametricSolid(const ElementBlock &p_block, const Tensor &p_reference,
                           std::optional<MaterialRegion> p_region = {});
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };
} // namespace torchfea
