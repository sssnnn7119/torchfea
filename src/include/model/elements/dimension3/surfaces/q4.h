#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Four-node quadrilateral for surface interpolation and quadrature.
    class Q4 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        ///
        /// @param[in] p_elems Zero-based node indices [element, local node].
        explicit Q4(torch::Tensor p_elems);
        /// Returns the face connectivity in triangulation order.
        ///
        /// @return Node rows making up each triangle in the surface triangulation.
        torch::Tensor trimesh() const override;
        /// Initializes interpolation and quadrature on the supplied part.
        ///
        /// @param[in] p_part Part supplying the reference node coordinates.
        void initialize(const Part &p_part) override;
    };
} // namespace torchfea
