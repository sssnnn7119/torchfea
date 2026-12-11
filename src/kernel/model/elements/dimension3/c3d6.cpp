#include "model/elements/dimension3/c3d6.h"

#include <array>
#include <cstdint>
#include <numbers>
#include <span>

namespace torchfea
{
    const SolidQuadrature &C3D6::quadrature() const
    {
        /// Positive two-point Gauss coordinate, retaining the original division by sqrt(3).
        static constexpr double gauss_coordinate = 1.0 / std::numbers::sqrt3;
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {0.5, -0.5, -0.5, -0.5, 0.0, 0.5,  0.5, 0.0, 0.5,  0.0,  0.0, 0.0, 0.0,  -0.5,
             0.0, 0.0,  0.5,  0.0,  0.0, -0.5, 0.0, 0.5, -0.5, -0.5, 0.5, 0.0, -0.5, -0.5,
             0.0, 0.5,  0.0,  0.0,  0.0, 0.0,  0.5, 0.0, 0.0,  0.5,  0.0, 0.0, 0.5,  0.0});
        static_assert(coefficients.size() == m_num_nodes_per_elem * 7);
        /// Original row-major natural integration coordinates [q,3].
        static constexpr auto points = std::to_array<double>(
            {1.0 / 3.0, 1.0 / 3.0, gauss_coordinate, 1.0 / 3.0, 1.0 / 3.0, -gauss_coordinate});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({1.0 / 2.0, 1.0 / 2.0});
        static_assert(points.size() == m_num_gaussian * 3);
        static_assert(weights.size() == m_num_gaussian);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto derivatives = make_derivatives<m_num_nodes_per_elem>(coefficients, points);
        static const SolidQuadrature rule = make_rule(derivatives, m_num_nodes_per_elem, weights);
        return rule;
    }
    std::span<const std::span<const int64_t>> C3D6::get_surface_nodes() const
    {
        /// Original local node rows for faces with 3 nodes.
        static constexpr std::array<std::array<int64_t, 3>, 2> triangular_faces{{{0, 2, 1}, {3, 4, 5}}};
        /// Original local node rows for faces with 4 nodes.
        static constexpr std::array<std::array<int64_t, 4>, 3> quadrilateral_faces{
            {{0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}}};
        /// Read-only views in the original Abaqus face order.
        static constexpr std::array<std::span<const int64_t>, 5> surface_nodes{
            triangular_faces[0], triangular_faces[1], quadrilateral_faces[0], quadrilateral_faces[1],
            quadrilateral_faces[2]};
        return surface_nodes;
    }
}  // namespace torchfea
