#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    class T3 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        explicit T3(torch::Tensor p_elems);
        /// Initializes interpolation and quadrature on the supplied part.
        void initialize(const Part &p_part) override;
    };
} // namespace torchfea
