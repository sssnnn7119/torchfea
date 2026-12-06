#pragma once
#include "model/elements/dimension3/base.h"

namespace torchfea
{
    /// Supplies the reference interpolation and quadrature for the C3D4 solid.
    class C3D4 final : public Element3D
    {
      public:
        /// Constructs a C3D4 element block with the shared three-dimensional integration.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        C3D4(const ElementBlock &p_block, const Tensor &p_reference,
             const std::optional<MaterialRegion> &p_region = {});
        /// Returns the reference rule in C3D4 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };

    /// Supplies the reference interpolation and quadrature for the C3D10 solid.
    class C3D10 final : public Element3D
    {
      public:
        /// Constructs a C3D10 element block with the shared three-dimensional integration.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        C3D10(const ElementBlock &p_block, const Tensor &p_reference,
              const std::optional<MaterialRegion> &p_region = {});
        /// Returns the reference rule in C3D10 node and quadrature order.
        /// @return Interpolation coefficients, quadrature and local faces.
        static const ReferenceCell &rule();
    };
} // namespace torchfea
