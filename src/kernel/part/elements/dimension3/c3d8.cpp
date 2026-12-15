#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/c3d20.h"

#include <array>
#include <cstdint>
#include <numbers>
#include <span>

namespace torchfea
{
    namespace
    {
        const bool registered = ElementDefinition::register_type<C3D8Definition>(); ///< Registers the C3D8 definition.

        /// Original local node rows for faces with 4 nodes.
        constexpr std::array<std::array<int64_t, 4>, 6> face_nodes{
            {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {0, 4, 7, 3}}};
    } // namespace

    std::shared_ptr<ElementDefinition> C3D8Definition::create_quadratic() const
    {
        auto target = std::make_shared<C3D20Definition>(std::vector<std::vector<int64_t>>{});
        this->_copy_contributions(*target);
        return target;
    }

    std::shared_ptr<BaseElement> C3D8Definition::_create_component() const
    {
        return std::shared_ptr<C3D8>(new C3D8(this->shared_from_this()));
    }

    constinit const std::array<std::span<const int64_t>, C3D8::m_num_surfaces> C3D8::m_surface_nodes{
        face_nodes[0], face_nodes[1], face_nodes[2], face_nodes[3], face_nodes[4], face_nodes[5]};

    const SolidQuadrature &C3D8::quadrature() const
    {
        /// Positive two-point Gauss coordinate, retaining the original division by sqrt(3).
        static constexpr double gauss_coordinate = 1.0 / std::numbers::sqrt3;

        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {0.125,  -0.125, -0.125, -0.125, 0.125,  0.125, 0.125,  0.0,    0.0,    0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    -0.125, 0.0,    0.0,   0.0,    0.125,  0.125,  -0.125, -0.125, -0.125, 0.125,
             -0.125, 0.0,    0.0,    0.0,    0.0,    0.0,   0.0,    0.0,    0.0,    0.0,    0.125,  0.0,    0.0,
             0.0,    0.125,  0.125,  0.125,  -0.125, 0.125, -0.125, -0.125, 0.0,    0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    -0.125, 0.0,   0.0,    0.0,    0.125,  -0.125, 0.125,  -0.125, -0.125,
             -0.125, 0.125,  0.0,    0.0,    0.0,    0.0,   0.0,    0.0,    0.0,    0.0,    0.0,    0.125,  0.0,
             0.0,    0.0,    0.125,  -0.125, -0.125, 0.125, 0.125,  -0.125, -0.125, 0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    0.0,    0.125, 0.0,    0.0,    0.0,    0.125,  0.125,  -0.125, 0.125,
             -0.125, -0.125, 0.125,  0.0,    0.0,    0.0,   0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    -0.125,
             0.0,    0.0,    0.0,    0.125,  0.125,  0.125, 0.125,  0.125,  0.125,  0.125,  0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    0.0,    0.0,   0.125,  0.0,    0.0,    0.0,    0.125,  -0.125, 0.125,
             0.125,  -0.125, 0.125,  -0.125, 0.0,    0.0,   0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,
             -0.125, 0.0,    0.0,    0.0});
        static_assert(coefficients.size() == m_num_nodes_per_elem * 20);

        /// Original row-major natural integration coordinates [q,3].
        static constexpr auto points = std::to_array<double>(
            {-gauss_coordinate, -gauss_coordinate, -gauss_coordinate, gauss_coordinate,  -gauss_coordinate,
             -gauss_coordinate, gauss_coordinate,  gauss_coordinate,  -gauss_coordinate, -gauss_coordinate,
             gauss_coordinate,  -gauss_coordinate, -gauss_coordinate, -gauss_coordinate, gauss_coordinate,
             gauss_coordinate,  -gauss_coordinate, gauss_coordinate,  gauss_coordinate,  gauss_coordinate,
             gauss_coordinate,  -gauss_coordinate, gauss_coordinate,  gauss_coordinate});

        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0});
        static_assert(points.size() == m_num_gaussian * 3);
        static_assert(weights.size() == m_num_gaussian);

        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static constexpr auto hessians = make_shape_hessians<m_num_nodes_per_elem>(coefficients, points);
        static const SolidQuadrature rule = make_rule(shape, hessians, m_num_nodes_per_elem, weights);
        return rule;
    }

    std::shared_ptr<BaseElement> C3D8::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<C3D8>(new C3D8());
        copy->m_definition = this->m_definition;
        this->Element3D::shallow_copy(*copy, p_device);
        return copy;
    }
} // namespace torchfea
