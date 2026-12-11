#include "model/elements/dimension3/element_3d.h"

#include <vector>

namespace torchfea
{
    SolidQuadrature Element3D::make_rule(const torch::Tensor &p_coefficients, const torch::Tensor &p_points,
                                         const torch::Tensor &p_weights)
    {
        constexpr int powers[][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0},
                                     {0, 1, 1}, {1, 0, 1}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                                     {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2}, {1, 0, 2},
                                     {2, 0, 1}, {1, 1, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}};
        std::vector<torch::Tensor> derivatives;
        for (int axis = 0; axis < 3; ++axis)
        {
            std::vector<torch::Tensor> columns;
            for (int64_t term = 0; term < p_coefficients.size(1); ++term)
            {
                auto value = torch::full({p_points.size(0)}, powers[term][axis], p_points.options());
                for (int dim = 0; dim < 3; ++dim)
                {
                    const int power = powers[term][dim] - (dim == axis);
                    if (power > 0)
                    {
                        value = value * p_points.select(1, dim).pow(power);
                    }
                }
                columns.push_back(value);
            }
            derivatives.push_back(torch::stack(columns, 1).matmul(p_coefficients.t()));
        }
        return {torch::stack(derivatives, 2), p_weights};
    }
}  // namespace torchfea
