#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    class Q8 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        explicit Q8(torch::Tensor p_elems);
        /// Returns the face connectivity in perimeter order.
        torch::Tensor surf_elems_circ() const override;
        /// Returns the face connectivity in triangulation order.
        torch::Tensor trimesh() const override;
        /// Initializes interpolation and quadrature on the supplied part.
        void initialize(const Part &p_part) override;
    };
} // namespace torchfea
