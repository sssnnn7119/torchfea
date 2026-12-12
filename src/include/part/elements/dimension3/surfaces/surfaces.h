#pragma once

#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace torchfea
{
    /// Prepares the interpolation groups of one named surface in T3, T6, Q4 and Q8 order.
    ///
    /// @param[in] p_faces Part-local face connectivity in Abaqus winding order.
    /// @return One surface definition for each interpolation type present in the selection.
    std::vector<std::shared_ptr<const SurfaceDefinition>>
    create_surface_definitions(std::vector<std::vector<int64_t>> p_faces);
}  // namespace torchfea
