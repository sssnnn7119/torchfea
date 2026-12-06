#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include "model/elements/materials/base.h"

namespace torchfea
{
    /// Builds the constitutive object from an imported block or a named material region.
    /// @param[in] p_block Element block with parameters in input order.
    /// @param[in] p_region Optional override for the material assigned to these cells.
    /// @param[in] p_device Device of the reference geometry.
    /// @return Material owned by the numerical element block.
    std::unique_ptr<BaseMaterial> make_material(const ElementBlock &p_block,
                                                const std::optional<MaterialRegion> &p_region,
                                                at::Device p_device);
} // namespace torchfea
