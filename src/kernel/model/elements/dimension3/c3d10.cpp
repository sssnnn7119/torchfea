#include "model/elements/dimension3/c3d10.h"

#include <cmath>

namespace torchfea
{
    const SolidQuadrature &C3D10::quadrature() const
    {
        static const auto rule = []
        {
            const auto coefficients = torch::tensor({{1.0, -3.0, -3.0, -3.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0},
                                                     {0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0},
                                                     {0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0},
                                                     {0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0},
                                                     {0.0, 4.0, 0.0, 0.0, -4.0, 0.0, -4.0, -4.0, 0.0, 0.0},
                                                     {0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0},
                                                     {0.0, 0.0, 4.0, 0.0, -4.0, -4.0, 0.0, 0.0, -4.0, 0.0},
                                                     {0.0, 0.0, 0.0, 4.0, 0.0, -4.0, -4.0, 0.0, 0.0, -4.0},
                                                     {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0},
                                                     {0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0}},
                                                    torch::kDouble);

            const auto weights = torch::tensor({1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0}, torch::kDouble);
            const auto points = torch::tensor({{0.1381966, 0.1381966, 0.1381966},
                                         {0.5854102, 0.1381966, 0.1381966},
                                         {0.1381966, 0.5854102, 0.1381966},
                                         {0.1381966, 0.1381966, 0.5854102}},
                                        torch::kDouble);
            return make_rule(coefficients, points, weights);
        }();
        return rule;
    }
}  // namespace torchfea
