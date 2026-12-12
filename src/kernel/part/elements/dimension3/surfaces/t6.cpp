#include "part/elements/dimension3/surfaces/t6.h"

#include <array>

namespace torchfea
{

    std::shared_ptr<BaseSurface> T6Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<T6Definition>(*this);
        }
        return std::shared_ptr<T6>(new T6(std::move(definition)));
    }

    void T6::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected T6Parameters.");
        this->m_parameters = parameters->clone();
    }

    T6Runtime &T6::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const T6Runtime &T6::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SurfaceRuntime> T6::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    const SurfaceQuadrature &T6::quadrature() const
    {
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients = std::to_array<double>(
            {1., -3., -3., 4.,  2.,  2., 0., -1., 0., 0., 2., 0., 0., 0., -1., 0.,  0., 2.,
             0., 4.,  0.,  -4., -4., 0., 0., 0.,  0., 4., 0., 0., 0., 0., 4.,  -4., 0., -4.});
        /// Original row-major natural integration coordinates [q,2].
        static constexpr auto points =
            std::to_array<double>({1. / 6., 1. / 6., 2. / 3., 1. / 6., 1. / 6., 2. / 3.});
        /// Original natural integration weights [q].
        static constexpr auto weights = std::to_array<double>({1. / 6., 1. / 6., 1. / 6.});
        static_assert(coefficients.size() == 6 * 6);
        static_assert(points.size() == 3 * 2);
        static_assert(weights.size() == 3);
        /// Shape data evaluated at compile time from the original coefficients and integration points.
        static constexpr auto shape = make_shape<m_num_nodes_per_elem>(coefficients, points);
        static const SurfaceQuadrature rule = make_rule(shape, m_num_nodes_per_elem, weights);
        return rule;
    }
}  // namespace torchfea
