#pragma once
#include "model/elements/dimension3/C3base.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the C3D4 solid.
    class C3D4 final : public Element_3D
    {
      public:
        /// Selects the C3D4 reference rule.
        C3D4();
        /// Returns the reference rule in C3D4 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the C3D10 solid.
    class C3D10 final : public Element_3D
    {
      public:
        /// Selects the C3D10 reference rule.
        C3D10();
        /// Returns the reference rule in C3D10 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
