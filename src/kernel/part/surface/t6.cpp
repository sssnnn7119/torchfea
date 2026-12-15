#include "part/surface/t6.h"

#include <array>

namespace torchfea
{
    namespace
    {
        const bool registered =
            BaseSurfaceDefinition::register_type<T6Definition>(1); ///< Registers the T6 interpolation.
    } // namespace

    std::shared_ptr<BaseSurface> T6Definition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<T6Definition>(*this);
        }
        return std::shared_ptr<T6>(new T6(std::move(definition)));
    }

    const SurfaceQuadrature &T6::quadrature() const
    {
        /// Original row-major shape polynomial coefficients [node,term].
        static constexpr auto coefficients =
            std::to_array<double>({1., -3., -3., 4.,  2.,  2., 0., -1., 0., 0., 2., 0., 0., 0., -1., 0.,  0., 2.,
                                   0., 4.,  0.,  -4., -4., 0., 0., 0.,  0., 4., 0., 0., 0., 0., 4.,  -4., 0., -4.});

        /// Original row-major natural integration coordinates [q,2].
        static constexpr auto points = std::to_array<double>({1. / 6., 1. / 6., 2. / 3., 1. / 6., 1. / 6., 2. / 3.});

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

    std::shared_ptr<BaseSurface> T6::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<T6>(new T6());
        copy->m_definition = this->m_definition;
        this->BaseSurface::shallow_copy(*copy, p_device);
        return copy;
    }
} // namespace torchfea
