#include "part/elements/dimension3/surfaces/q8.h"

#include <array>

namespace torchfea
{

    std::shared_ptr<BaseSurface> Q8Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<Q8Definition>(*this);
        }
        return std::shared_ptr<Q8>(new Q8(std::move(definition)));
    }

    void Q8::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected Q8Parameters.");
        this->m_parameters = parameters->clone();
    }

    Q8Runtime &Q8::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const Q8Runtime &Q8::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SurfaceRuntime> Q8::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    const SurfaceQuadrature &Q8::quadrature() const
    {
        /// Positive three-point Gauss coordinate, sqrt(3/5), rounded to double.
        static constexpr double gauss_coordinate = 0.7745966692414834;
        /// Original one-dimensional three-point integration weights.
        static constexpr double first_weight = 5.0 / 9.0;
        static constexpr double second_weight = 8.0 / 9.0;
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {-.25, 0., 0.,  .25, .25, .25, -.25, -.25, -.25, 0.,  0., -.25, .25, .25, -.25, .25,
             -.25, 0., 0.,  .25, .25, .25, .25,  .25,  -.25, 0.,  0., -.25, .25, .25, .25,  -.25,
             .5,   0., -.5, 0.,  -.5, 0.,  .5,   0.,   .5,   .5,  0., 0.,   0.,  -.5, 0.,   -.5,
             .5,   0., .5,  0.,  -.5, 0.,  -.5,  0.,   .5,   -.5, 0., 0.,   0.,  -.5, 0.,   .5});
        /// Original row-major natural integration coordinates [q,2].
        static constexpr auto points = std::to_array<double>(
            {-gauss_coordinate, -gauss_coordinate, 0., -gauss_coordinate, gauss_coordinate, -gauss_coordinate,
             -gauss_coordinate, 0., 0., 0., gauss_coordinate, 0., -gauss_coordinate, gauss_coordinate, 0.,
             gauss_coordinate, gauss_coordinate, gauss_coordinate});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>(
            {first_weight * first_weight, second_weight * first_weight, first_weight * first_weight,
             first_weight * second_weight, second_weight * second_weight, first_weight * second_weight,
             first_weight * first_weight, second_weight * first_weight, first_weight * first_weight});
        static_assert(coefficients.size() == 8 * 8);
        static_assert(points.size() == 9 * 2);
        static_assert(weights.size() == 9);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static const SurfaceQuadrature rule = make_rule(shape, m_num_nodes_per_elem, weights);
        return rule;
    }
}  // namespace torchfea
