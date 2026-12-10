#pragma once
#include "model/elements/dimension3/element_3d.h"
namespace torchfea
{
    /// Isoparametric 10-node solid with the TorchFEA reference quadrature.
    class C3D10 final : public Element3D
    {
    public:
        using Element3D::Element3D;
        const SolidQuadrature &quadrature() const override;
    };
}  // namespace torchfea
