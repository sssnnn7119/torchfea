#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>

namespace torchfea
{
    /// Original 4-node surface interpolation and natural integration rule.
    class Q4 final : public BaseSurface
    {
    public:
        using BaseSurface::BaseSurface;

        static constexpr int64_t m_num_nodes_per_elem = 4;  ///< Fixed nodes per surface element.
        static constexpr int64_t m_num_gaussian = 4;        ///< Fixed natural integration points.

        /// Provides this surface type's original shape values, derivatives and integration weights.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        const SurfaceQuadrature &quadrature() const override;
    };
}  // namespace torchfea
