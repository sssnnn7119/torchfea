#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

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
}  // namespace torchfea
