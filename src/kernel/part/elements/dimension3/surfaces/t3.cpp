#include "part/elements/dimension3/surfaces/t3.h"

#include <array>

namespace torchfea
{

    std::shared_ptr<BaseSurface> T3Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<T3Definition>(*this);
        }
        return std::shared_ptr<T3>(new T3(std::move(definition)));
    }

    void T3::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected T3Parameters.");
        this->m_parameters = parameters->clone();
    }

    T3Runtime &T3::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const T3Runtime &T3::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SurfaceRuntime> T3::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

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
