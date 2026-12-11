#pragma once

#include "model/elements/dimension3/element_3d.h"

#include <cstdint>
#include <span>
namespace torchfea
{
    /// Isoparametric 15-node solid with the TorchFEA reference quadrature.
    class C3D15 final : public Element3D
    {
    public:
        using Element3D::Element3D;

        static constexpr int64_t m_num_nodes_per_elem = 15;  ///< Fixed nodes per solid element.
        static constexpr int64_t m_num_gaussian = 9;         ///< Fixed natural integration points.
        static constexpr int64_t m_num_surfaces = 5;         ///< Fixed number of Abaqus element faces.

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Read-only natural shape derivatives [q,node,3] and weights [q].
        const SolidQuadrature &quadrature() const override;

        /// Provides this solid type's original Abaqus face node ordering.
        ///
        /// @return Read-only local face-node views with static storage, including any midside nodes.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override;
    };
}  // namespace torchfea
