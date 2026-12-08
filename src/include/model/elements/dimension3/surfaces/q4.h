#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    class Q4 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        explicit Q4(torch::Tensor p_elems);
        /// Returns the face connectivity in triangulation order.
        torch::Tensor trimesh() const override;
        /// Initializes interpolation and quadrature on the supplied part.
        void initialize(const Part &p_part) override;
    };
} // namespace torchfea
