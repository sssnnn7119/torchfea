#include "part/elements/dimension3/c3d20.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace torchfea
{
    namespace
    {
        /// Fixed tensor-product integration data for the quadratic hexahedron.
        struct TensorProductQuadrature
        {
            std::array<double, C3D20::m_num_gaussian * 3> m_points{};  ///< Row-major natural points [q,3].
            std::array<double, C3D20::m_num_gaussian> m_weights{};     ///< Natural weights [q].
        };

        /// Generates the original three-dimensional product rule during constant evaluation.
        ///
        /// @param[in] p_coordinates One-dimensional natural coordinates in the original order.
        /// @param[in] p_weights One-dimensional natural weights in matching order.
        /// @return Fixed product points and weights, with the third coordinate varying fastest.
        constexpr TensorProductQuadrature make_tensor_product_rule(const std::array<double, 3> &p_coordinates,
                                                                   const std::array<double, 3> &p_weights)
        {
            TensorProductQuadrature result;
            std::size_t point_index = 0;
            for (std::size_t first_index = 0; first_index < 3; ++first_index)
            {
                for (std::size_t second_index = 0; second_index < 3; ++second_index)
                {
                    for (std::size_t third_index = 0; third_index < 3; ++third_index)
                    {
                        result.m_weights[point_index] =
                            p_weights[first_index] * p_weights[second_index] * p_weights[third_index];
                        result.m_points[point_index * 3] = p_coordinates[first_index];
                        result.m_points[point_index * 3 + 1] = p_coordinates[second_index];
                        result.m_points[point_index * 3 + 2] = p_coordinates[third_index];
                        ++point_index;
                    }
                }
            }
            return result;
        }
    }  // namespace

    std::shared_ptr<BaseElement> C3D20Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<C3D20Definition>(*this);
        }
        return std::shared_ptr<C3D20>(new C3D20(std::move(definition)));
    }

    namespace
    {
        /// Original local node rows for faces with 8 nodes.
        constexpr std::array<std::array<int64_t, 8>, 6> face_nodes{{{0, 3, 2, 1, 11, 10, 9, 8},
                                                                           {4, 5, 6, 7, 12, 13, 14, 15},
                                                                           {0, 1, 5, 4, 8, 17, 12, 16},
                                                                           {1, 2, 6, 5, 9, 18, 13, 17},
                                                                           {2, 3, 7, 6, 10, 19, 14, 18},
                                                                           {0, 4, 7, 3, 16, 15, 19, 11}}};
    }  // namespace

    constinit const std::array<std::span<const int64_t>, C3D20::m_num_surfaces> C3D20::m_surface_nodes{
        face_nodes[0], face_nodes[1], face_nodes[2],
        face_nodes[3], face_nodes[4], face_nodes[5]};

    void C3D20::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected C3D20Parameters.");
        this->m_parameters = parameters->clone();
    }

    C3D20Runtime &C3D20::get_runtime(const torch::Device p_device)
    {
        return static_cast<Runtime &>(this->Element3D::get_runtime(p_device));
    }

    const C3D20Runtime &C3D20::get_runtime(const torch::Device p_device) const
    {
        return static_cast<const Runtime &>(this->Element3D::get_runtime(p_device));
    }

    std::shared_ptr<const C3D20Runtime> C3D20::get_shared_runtime(const torch::Device p_device) const
    {
        return std::static_pointer_cast<const Runtime>(this->Element3D::get_shared_runtime(p_device));
    }

    const SolidQuadrature &C3D20::quadrature() const
    {
        /// Positive three-point Gauss coordinate, sqrt(3/5), rounded to double.
        static constexpr double gauss_coordinate = 0.7745966692414834;
        // Start with trilinear corner functions. Each edge contributes its quadratic
        // midpoint function and subtracts half of that function from each endpoint.
        static constexpr auto coefficients = []
        {
            constexpr int corners[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                                           {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
            constexpr int edges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                          {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
            constexpr auto terms = m_powers.size();
            std::array<double, m_num_nodes_per_elem * terms> table{};
            for (std::size_t term = 0; term < terms; ++term)
            {
                const auto &powers = m_powers[term];
                for (int node = 0; node < 8; ++node)
                {
                    double value = .125;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const auto power = powers[axis];
                        value *= power == 0 ? 1 : (power == 1 ? corners[node][axis] : 0);
                    }
                    table[node * terms + term] = value;
                }
                for (int edge = 0; edge < 12; ++edge)
                {
                    const auto [a, b] = edges[edge];
                    // Along an edge use (1 - x^2), across it use (1 + sign * x).
                    double value = .25;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const auto power = powers[axis];
                        if (corners[a][axis] != corners[b][axis])
                        {
                            value *= power == 0 ? 1 : (power == 2 ? -1 : 0);
                        }
                        else
                        {
                            value *= power == 0 ? 1 : (power == 1 ? corners[a][axis] : 0);
                        }
                    }
                    table[(8 + edge) * terms + term] = value;
                    table[a * terms + term] -= .5 * value;
                    table[b * terms + term] -= .5 * value;
                }
            }
            return table;
        }();
        /// Original product points and weights generated at compile time.
        static constexpr auto quadrature_data =
            make_tensor_product_rule(std::array{-gauss_coordinate, 0.0, gauss_coordinate},
                                     std::array{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0});
        static_assert(quadrature_data.m_points.size() == m_num_gaussian * 3);
        static_assert(quadrature_data.m_weights.size() == m_num_gaussian);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape =
            make_shape<m_num_nodes_per_elem>(coefficients, quadrature_data.m_points);
        static constexpr auto hessians = make_shape_hessians<m_num_nodes_per_elem>(coefficients, quadrature_data.m_points);
        static const SolidQuadrature rule =
            make_rule(shape, hessians, m_num_nodes_per_elem, quadrature_data.m_weights);
        return rule;
    }
}  // namespace torchfea
