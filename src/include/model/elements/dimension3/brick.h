#pragma once
#include "model/elements/dimension3/C3base.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the C3D8 solid.
    class C3D8 final : public Element_3D
    {
      public:
        /// Selects the C3D8 reference rule.
        C3D8();
        /// Returns the reference rule in C3D8 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the C3D20 solid.
    class C3D20 final : public Element_3D
    {
      public:
        /// Selects the C3D20 reference rule.
        C3D20();
        /// Returns the reference rule in C3D20 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
