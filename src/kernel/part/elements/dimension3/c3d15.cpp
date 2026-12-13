#include "part/elements/dimension3/c3d15.h"

#include <array>
#include <cstdint>
#include <span>

namespace torchfea
{
    namespace
    {
        /// Midside nodes follow the directed edges of each triangular face.
        constexpr std::array<std::array<int64_t, 6>, 2> triangular_faces{
            {{0, 2, 1, 8, 7, 6}, {3, 4, 5, 9, 10, 11}}};
        /// Original local node rows for faces with 8 nodes.
        constexpr std::array<std::array<int64_t, 8>, 3> quadrilateral_faces{
            {{0, 1, 4, 3, 6, 13, 9, 12}, {1, 2, 5, 4, 7, 14, 10, 13}, {2, 0, 3, 5, 8, 12, 11, 14}}};
    }  // namespace

    std::shared_ptr<BaseElement> C3D15Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<C3D15Definition>(*this);
        }
        return std::shared_ptr<C3D15>(new C3D15(std::move(definition)));
    }

    constinit const std::array<std::span<const int64_t>, C3D15::m_num_surfaces> C3D15::m_surface_nodes{
        triangular_faces[0], triangular_faces[1], quadrilateral_faces[0],
        quadrilateral_faces[1], quadrilateral_faces[2]};

    void C3D15::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected C3D15Parameters.");
        this->m_parameters = parameters->clone();
    }

    C3D15Runtime &C3D15::get_runtime(const torch::Device p_device)
    {
        return static_cast<Runtime &>(this->Element3D::get_runtime(p_device));
    }

    const C3D15Runtime &C3D15::get_runtime(const torch::Device p_device) const
    {
        return static_cast<const Runtime &>(this->Element3D::get_runtime(p_device));
    }

    std::shared_ptr<const C3D15Runtime> C3D15::get_shared_runtime(const torch::Device p_device) const
    {
        return std::static_pointer_cast<const Runtime>(this->Element3D::get_shared_runtime(p_device));
    }

    const SolidQuadrature &C3D15::quadrature() const
    {
        /// Positive three-point Gauss coordinate, sqrt(3/5), rounded to double.
        static constexpr double gauss_coordinate = 0.7745966692414834;
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {0.0,  -1.0, -1.0, -0.5, 2.0,  1.5,  1.5,  1.0, 1.0,  0.5,  0.0,  0.0,  -1.0, -0.5, -0.5, -1.0,
             -2.0, 0.0,  0.0,  0.0,  0.0,  -1.0, 0.0,  0.0, 0.0,  0.0,  0.5,  1.0,  0.0,  0.0,  0.0,  0.0,
             0.0,  0.0,  0.5,  -1.0, 0.0,  0.0,  0.0,  0.0, 0.0,  0.0,  -1.0, 0.0,  0.0,  0.5,  0.0,  0.0,
             1.0,  0.0,  0.0,  0.0,  -1.0, 0.5,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  -1.0, -1.0, 0.5,
             2.0,  -1.5, -1.5, 1.0,  1.0,  0.5,  0.0,  0.0, 1.0,  -0.5, -0.5, 1.0,  2.0,  0.0,  0.0,  0.0,
             0.0,  -1.0, 0.0,  0.0,  0.0,  0.0,  -0.5, 1.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  1.0,
             0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  -1.0, 0.0, 0.0,  -0.5, 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,
             1.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0,  2.0,  0.0,  0.0,  -2.0, 0.0,  -2.0, -2.0,
             0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  2.0, 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
             2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0,  -2.0, 0.0,  0.0,  0.0,
             0.0,  0.0,  2.0,  0.0,  -2.0, -2.0, 0.0,  0.0, -2.0, 0.0,  0.0,  0.0,  2.0,  0.0,  0.0,  0.0,
             2.0,  0.0,  0.0,  0.0,  0.0,  2.0,  0.0,  0.0, -2.0, 0.0,  2.0,  -2.0, 0.0,  0.0,  0.0,  0.0,
             0.0,  0.0,  0.0,  -2.0, -2.0, 0.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0,  2.0,  0.0,  0.0,  0.0,
             0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  2.0,  0.0,
             -2.0, 2.0,  0.0,  0.0,  -2.0, 0.0,  0.0,  0.0, -2.0, 0.0,  0.0,  0.0,  -2.0, 0.0,  0.0,  0.0,
             1.0,  -1.0, -1.0, 0.0,  0.0,  0.0,  0.0,  0.0, 0.0,  -1.0, 0.0,  0.0,  0.0,  1.0,  1.0,  0.0,
             0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
             0.0,  0.0,  -1.0, 0.0,  0.0,  0.0,  0.0,  0.0, 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,
             0.0,  0.0,  0.0,  0.0,  0.0,  -1.0, 0.0,  0.0, 0.0,  0.0,  0.0,  0.0});
        static_assert(coefficients.size() == m_num_nodes_per_elem * 20);
        /// Original row-major natural integration coordinates [q,3].
        static constexpr auto points = std::to_array<double>({1.0 / 6.0, 1.0 / 6.0, -gauss_coordinate,
                                                              2.0 / 3.0, 1.0 / 6.0, -gauss_coordinate,
                                                              1.0 / 6.0, 2.0 / 3.0, -gauss_coordinate,
                                                              1.0 / 6.0, 1.0 / 6.0, 0.0,
                                                              2.0 / 3.0, 1.0 / 6.0, 0.0,
                                                              1.0 / 6.0, 2.0 / 3.0, 0.0,
                                                              1.0 / 6.0, 1.0 / 6.0, gauss_coordinate,
                                                              2.0 / 3.0, 1.0 / 6.0, gauss_coordinate,
                                                              1.0 / 6.0, 2.0 / 3.0, gauss_coordinate});
        /// Original natural integration weights [q].
        static constexpr auto weights =
            std::to_array<double>({5.0 / 54.0, 5.0 / 54.0, 5.0 / 54.0, 8.0 / 54.0, 8.0 / 54.0, 8.0 / 54.0,
                                   5.0 / 54.0, 5.0 / 54.0, 5.0 / 54.0});
        static_assert(points.size() == m_num_gaussian * 3);
        static_assert(weights.size() == m_num_gaussian);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static constexpr auto hessians = make_shape_hessians<m_num_nodes_per_elem>(coefficients, points);
        static const SolidQuadrature rule = make_rule(shape, hessians, m_num_nodes_per_elem, weights);
        return rule;
    }
}  // namespace torchfea
