#pragma once
#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the T3 surface.
    class T3 final : public BaseSurface
    {
      public:
        /// Constructs the T3 reference surface.
        T3();
        /// Returns the reference rule in T3 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the T6 surface.
    class T6 final : public BaseSurface
    {
      public:
        /// Constructs the T6 reference surface.
        T6();
        /// Returns the reference rule in T6 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
