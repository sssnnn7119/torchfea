#include "model/elements/reference_cell.h"
#include "model/elements/factory.h"
#include "model/elements/dimension3/surfaces/base_surface.h"
#include <cmath>
#include <map>
#include <stdexcept>

namespace torchfea
{
    const ReferenceCell &reference_cell(const std::string &p_name)
    {
        if (p_name.starts_with("C3D"))
            return solid_reference_cell(p_name);
        return reference_surface(p_name).reference();
    }

    const std::string &surface_name(size_t p_width)
    {
        static const std::map<size_t, std::string> names{{3, "T3"}, {4, "Q4"}, {6, "T6"}, {8, "Q8"}};
        return names.at(p_width);
    }

    std::span<const std::array<int, 3>> polynomial_powers(int p_dimension)
    {
        using Powers = std::array<int, 3>;
        static const Powers solid[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0},
                                       {0, 1, 1}, {1, 0, 1}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                                       {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2}, {1, 0, 2},
                                       {2, 0, 1}, {1, 1, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}};
        static const Powers surface[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                         {2, 0, 0}, {0, 2, 0}, {2, 1, 0}, {1, 2, 0}};
        return p_dimension == 3 ? std::span<const Powers>(solid) : std::span<const Powers>(surface);
    }

    std::pair<Tensor, Tensor> ReferenceCell::shape_functions() const
    {
        const auto powers = polynomial_powers(m_dimension);
        const int64_t points = m_points.size(), width = m_coefficients.size();
        auto n = at::zeros({points, width}, at::kDouble);
        auto dn = at::zeros({points, m_dimension, width}, at::kDouble);
        auto values = n.accessor<double, 2>();
        auto gradients = dn.accessor<double, 3>();
        for (int64_t g = 0; g < points; ++g)
            for (int64_t node = 0; node < width; ++node)
                for (size_t term = 0; term < m_coefficients[node].size(); ++term)
                {
                    const double coefficient = m_coefficients[node][term];
                    if (coefficient == 0)
                        continue;
                    const auto monomial = [&](int derivative) {
                        double value = coefficient;
                        for (int axis = 0; axis < m_dimension; ++axis)
                        {
                            int power = powers[term][axis];
                            if (axis == derivative)
                            {
                                if (power == 0)
                                    return 0.0;
                                value *= power--;
                            }
                            value *= std::pow(m_points[g][axis], power);
                        }
                        return value;
                    };
                    values[g][node] += monomial(-1);
                    for (int axis = 0; axis < m_dimension; ++axis)
                        gradients[g][axis][node] += monomial(axis);
                }
        return {n, dn};
    }
} // namespace torchfea
