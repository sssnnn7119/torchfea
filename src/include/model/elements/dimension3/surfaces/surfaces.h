#pragma once
#include "model/elements/dimension3/surfaces/base_surface.h"
#include <memory>

namespace torchfea
{
    using SurfaceList = std::vector<std::shared_ptr<BaseSurface>>;
    /// Creates the surface class corresponding to the number of local nodes.
    std::shared_ptr<BaseSurface> initialize_surfaces(const torch::Tensor &p_surface_elems);
    /// Concatenates each surface family in its original order.
    SurfaceList merge_surfaces(const SurfaceList &p_surfaces);
} // namespace torchfea
