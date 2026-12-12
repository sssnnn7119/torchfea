#include "part/elements/dimension3/surfaces/q4.h"

#include <array>
#include <numbers>

namespace torchfea
{

    std::shared_ptr<BaseSurface> Q4Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<Q4Definition>(*this);
        }
        return std::shared_ptr<Q4>(new Q4(std::move(definition)));
    }

    void Q4::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected Q4Parameters.");
        this->m_parameters = parameters->clone();
    }

    Q4Runtime &Q4::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const Q4Runtime &Q4::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SurfaceRuntime> Q4::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    const SurfaceQuadrature &Q4::quadrature() const
    {
        /// Positive two-point Gauss coordinate, retaining the original division by sqrt(3).
        static constexpr double gauss_coordinate = 1.0 / std::numbers::sqrt3;
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {.25, -.25, -.25, .25, .25, .25, -.25, -.25, .25, .25, .25, .25, .25, -.25, .25, -.25});
        /// Original row-major natural integration coordinates [q,2].
        static constexpr auto points =
            std::to_array<double>({-gauss_coordinate, -gauss_coordinate, gauss_coordinate, -gauss_coordinate,
                                   gauss_coordinate, gauss_coordinate, -gauss_coordinate, gauss_coordinate});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({1.0, 1.0, 1.0, 1.0});
        static_assert(coefficients.size() == 4 * 4);
        static_assert(points.size() == 4 * 2);
        static_assert(weights.size() == 4);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static const SurfaceQuadrature rule = make_rule(shape, m_num_nodes_per_elem, weights);
        return rule;
    }
}  // namespace torchfea
