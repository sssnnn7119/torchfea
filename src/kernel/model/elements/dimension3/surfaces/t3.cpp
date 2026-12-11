#include "model/elements/dimension3/surfaces/t3.h"

#include <array>

namespace torchfea
{
    const SurfaceQuadrature &T3::quadrature() const
    {
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>({1., -1., -1., 0., 1., 0., 0., 0., 1.});
        /// Original row-major natural integration coordinates [q,2].
        static constexpr auto points = std::to_array<double>({1. / 3., 1. / 3.});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({.5});
        static_assert(coefficients.size() == 3 * 3);
        static_assert(points.size() == 1 * 2);
        static_assert(weights.size() == 1);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static const SurfaceQuadrature rule = make_rule(shape, m_num_nodes_per_elem, weights);
        return rule;
    }
}  // namespace torchfea
