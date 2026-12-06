#pragma once
#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the Q4 surface.
    class Q4 final : public BaseSurface
    {
      public:
        /// Constructs the Q4 reference surface.
        Q4();
        /// Returns the reference rule in Q4 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the Q8 surface.
    class Q8 final : public BaseSurface
    {
      public:
        /// Constructs the Q8 reference surface.
        Q8();
        /// Returns the reference rule in Q8 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
