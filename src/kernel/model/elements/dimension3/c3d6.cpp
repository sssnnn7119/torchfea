#include "model/elements/dimension3/c3d6.h"

#include <cmath>

namespace torchfea
{
    const SolidQuadrature &C3D6::quadrature() const
    {
        static const auto rule = []
        {
            const auto coefficients = torch::tensor({{0.5, -0.5, -0.5, -0.5, 0.0, 0.5, 0.5},
                                                     {0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5},
                                                     {0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0},
                                                     {0.5, -0.5, -0.5, 0.5, 0.0, -0.5, -0.5},
                                                     {0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5},
                                                     {0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0}},
                                                    torch::kDouble);

            const auto weights = torch::tensor({1.0 / 2.0, 1.0 / 2.0}, torch::kDouble);
            const auto points = torch::tensor(
                {{1.0 / 3.0, 1.0 / 3.0, 1.0 / std::sqrt(3.0)}, {1.0 / 3.0, 1.0 / 3.0, -1.0 / std::sqrt(3.0)}},
                torch::kDouble);
            return make_rule(coefficients, points, weights);
        }();
        return rule;
    }
}  // namespace torchfea
