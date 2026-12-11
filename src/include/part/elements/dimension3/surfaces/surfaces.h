#pragma once

#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace torchfea
{
    /// Creates the original surface type matching the supplied face connectivity.
    ///
    /// @param[in] p_elems Nonempty equally sized part-local face-node rows, with 3, 6, 4 or 8 nodes.
    /// @return New T3, T6, Q4 or Q8 component with empty reference caches.
    std::shared_ptr<BaseSurface> create_surface(std::vector<std::vector<int64_t>> p_elems);

    /// Prepares the interpolation groups of one named surface in T3, T6, Q4 and Q8 order.
    ///
    /// @param[in] p_faces Part-local face connectivity in Abaqus winding order.
    /// @return One surface model for each interpolation type present in the selection.
    std::vector<std::shared_ptr<BaseSurface>>
    create_surfaces(std::vector<std::vector<int64_t>> p_faces);
}  // namespace torchfea
