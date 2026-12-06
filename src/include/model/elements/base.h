#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include "model/elements/materials/base.h"
#include "model/elements/reference_cell.h"
#include "model/energy_block.h"

namespace torchfea
{
    /// Owns the connectivity and constitutive model of a solid element block.
    class BaseElement : public EnergyBlock
    {
      protected:
        /// Binds the elements in a block to their reference topology and material.
        /// @param[in] p_cell Reference interpolation, quadrature and local faces.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_region Optional material assignment for this block.
        /// @param[in] p_device Device of the reference geometry.
        BaseElement(const ReferenceCell &p_cell, const ElementBlock &p_block,
                    const std::optional<MaterialRegion> &p_region, at::Device p_device);

        std::unique_ptr<BaseMaterial> m_material;
    };
} // namespace torchfea
