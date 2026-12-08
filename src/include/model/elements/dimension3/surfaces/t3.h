#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Three-node triangle for surface interpolation and quadrature.
    class T3 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        ///
        /// @param[in] p_elems Zero-based node indices [element, local node].
        explicit T3(torch::Tensor p_elems);
        /// Initializes interpolation and quadrature on the supplied part.
        ///
        /// @param[in] p_part Part supplying the reference node coordinates.
        void initialize(const Part &p_part) override;
    };
} // namespace torchfea
