#include "part/elements/dimension3/c3d8.h"

#include <array>
#include <cstdint>
#include <numbers>
#include <span>

namespace torchfea
{
    namespace
    {
        /// Original local node rows for faces with 4 nodes.
        constexpr std::array<std::array<int64_t, 4>, 6> face_nodes{
            {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {0, 4, 7, 3}}};
    }  // namespace

    std::shared_ptr<BaseElement> C3D8Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<C3D8Definition>(*this);
        }
        return std::shared_ptr<C3D8>(new C3D8(std::move(definition)));
    }

    constinit const std::array<std::span<const int64_t>, C3D8::m_num_surfaces> C3D8::m_surface_nodes{
        face_nodes[0], face_nodes[1], face_nodes[2],
        face_nodes[3], face_nodes[4], face_nodes[5]};

    void C3D8::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected C3D8Parameters.");
        this->m_parameters = parameters->clone();
    }

    C3D8Runtime &C3D8::get_runtime(const torch::Device p_device)
    {
        return static_cast<Runtime &>(this->Element3D::get_runtime(p_device));
    }

    const C3D8Runtime &C3D8::get_runtime(const torch::Device p_device) const
    {
        return static_cast<const Runtime &>(this->Element3D::get_runtime(p_device));
    }

    std::shared_ptr<const C3D8Runtime> C3D8::get_shared_runtime(const torch::Device p_device) const
    {
        return std::static_pointer_cast<const Runtime>(this->Element3D::get_shared_runtime(p_device));
    }

    const SolidQuadrature &C3D8::quadrature() const
    {
        /// Positive two-point Gauss coordinate, retaining the original division by sqrt(3).
        static constexpr double gauss_coordinate = 1.0 / std::numbers::sqrt3;
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {0.125,  -0.125, -0.125, -0.125, 0.125,  0.125,  0.125,  0.0,    0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    -0.125, 0.0,    0.0,    0.0,    0.125,  0.125,  -0.125, -0.125,
             -0.125, 0.125,  -0.125, 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,
             0.125,  0.0,    0.0,    0.0,    0.125,  0.125,  0.125,  -0.125, 0.125,  -0.125, -0.125, 0.0,
             0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    -0.125, 0.0,    0.0,    0.0,
             0.125,  -0.125, 0.125,  -0.125, -0.125, -0.125, 0.125,  0.0,    0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    0.125,  0.0,    0.0,    0.0,    0.125,  -0.125, -0.125, 0.125,
             0.125,  -0.125, -0.125, 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,
             0.125,  0.0,    0.0,    0.0,    0.125,  0.125,  -0.125, 0.125,  -0.125, -0.125, 0.125,  0.0,
             0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    -0.125, 0.0,    0.0,    0.0,
             0.125,  0.125,  0.125,  0.125,  0.125,  0.125,  0.125,  0.0,    0.0,    0.0,    0.0,    0.0,
             0.0,    0.0,    0.0,    0.0,    0.125,  0.0,    0.0,    0.0,    0.125,  -0.125, 0.125,  0.125,
             -0.125, 0.125,  -0.125, 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,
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
}  // namespace torchfea
