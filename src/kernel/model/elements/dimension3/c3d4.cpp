#include "model/elements/dimension3/c3d4.h"

#include <cmath>

namespace torchfea
{
    const SolidQuadrature &C3D4::quadrature() const
    {
        static const auto rule = []
        {
            const auto coefficients = torch::tensor(
                {{1.0, -1.0, -1.0, -1.0}, {0.0, 1.0, 0.0, 0.0}, {0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}},
                torch::kDouble);

            const auto weights = torch::tensor({1.0 / 6.0}, torch::kDouble);
            const auto points = torch::tensor({{0.25, 0.25, 0.25}}, torch::kDouble);
            return make_rule(coefficients, points, weights);
        }();
        return rule;
    }
}  // namespace torchfea
