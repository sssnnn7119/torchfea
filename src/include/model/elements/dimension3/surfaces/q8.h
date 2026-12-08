#pragma once

#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Eight-node quadrilateral for surface interpolation and quadrature.
    class Q8 : public BaseSurface
    {
      public:
        /// Constructs the surface from its nodal connectivity.
        ///
        /// @param[in] p_elems Zero-based node indices [element, local node].
        explicit Q8(torch::Tensor p_elems);
        /// Returns the face connectivity in perimeter order.
        ///
        /// @return Face node rows ordered around the perimeter.
        torch::Tensor surf_elems_circ() const override;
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
