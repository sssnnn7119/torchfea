#pragma once
#include "model/elements/dimension3/C3base.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the C3D6 solid.
    class C3D6 final : public Element_3D
    {
      public:
        /// Selects the C3D6 reference rule.
        C3D6();
        /// Returns the reference rule in C3D6 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the C3D15 solid.
    class C3D15 final : public Element_3D
    {
      public:
        /// Selects the C3D15 reference rule.
        C3D15();
        /// Returns the reference rule in C3D15 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
