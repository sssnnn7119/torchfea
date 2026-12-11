#include "model/elements/dimension3/c3d4.h"

#include <array>
#include <cstdint>
#include <span>

namespace torchfea
{
    const SolidQuadrature &C3D4::quadrature() const
    {
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {1.0, -1.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0});
        static_assert(coefficients.size() == m_num_nodes_per_elem * 4);
        /// Original row-major natural integration coordinates [q,3].
        static constexpr auto points = std::to_array<double>({0.25, 0.25, 0.25});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({1.0 / 6.0});
        static_assert(points.size() == m_num_gaussian * 3);
        static_assert(weights.size() == m_num_gaussian);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto derivatives = make_derivatives<m_num_nodes_per_elem>(coefficients, points);
        static const SolidQuadrature rule = make_rule(derivatives, m_num_nodes_per_elem, weights);
        return rule;
    }
    std::span<const std::span<const int64_t>> C3D4::get_surface_nodes() const
    {
        /// Original local node rows for faces with 3 nodes.
        static constexpr std::array<std::array<int64_t, 3>, 4> face_nodes{
            {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}}};
        /// Read-only views in the original Abaqus face order.
        static constexpr std::array<std::span<const int64_t>, 4> surface_nodes{face_nodes[0], face_nodes[1],
                                                                               face_nodes[2], face_nodes[3]};
        return surface_nodes;
    }
}  // namespace torchfea
