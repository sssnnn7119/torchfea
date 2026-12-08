#pragma once
#include "model/elements/dimension3/surfaces/base_surface.h"

#include <memory>
#include <vector>

namespace torchfea
{
    /// Creates the surface class corresponding to the number of local nodes.
    ///
    /// @param[in] p_surface_elems Zero-based connectivity [face, local node].
    /// @return Surface block with the interpolation appropriate to its number of nodes.
    std::shared_ptr<BaseSurface> initialize_surfaces(const torch::Tensor &p_surface_elems);
    /// Concatenates each surface family in its original order.
    ///
    /// @param[in] p_surfaces Ordered surface blocks to group by element family.
    /// @return Concatenated surface blocks grouped by family.
    std::vector<std::shared_ptr<BaseSurface>> merge_surfaces(
        const std::vector<std::shared_ptr<BaseSurface>> &p_surfaces);
} // namespace torchfea
