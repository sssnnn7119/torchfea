#pragma once

#include "model/elements/dimension3/element_3d.h"
namespace torchfea
{
    /// Isoparametric 15-node solid with the TorchFEA reference quadrature.
    class C3D15 final : public Element3D
    {
    public:
        using Element3D::Element3D;

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Read-only natural shape derivatives [q,node,3] and weights [q].
        const SolidQuadrature &quadrature() const override;
    };
}  // namespace torchfea
