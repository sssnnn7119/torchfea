#include "model/loads/pressure_block.h"
namespace torchfea
{
    PressureBlock::PressureBlock(const std::vector<Face> &p_faces)
    {
        if (p_faces.empty())
        {
            throw std::invalid_argument("Empty pressure surface");
        }
        m_nodes = connectivity(p_faces);
    }
    PressureBlock::PressureBlock(const std::vector<int32_t> &p_indices)
    {
        m_nodes = at::tensor(p_indices, at::kLong).view({-1, 3});
    }
    CellResponse PressureBlock::evaluate(const Tensor &p_positions, int64_t, bool p_derivatives,
                                         bool p_tangent) const
    {
        const auto first = p_positions.select(1, 0);
        const auto second = p_positions.select(1, 1);
        const auto third = p_positions.select(1, 2);
        const auto normal = at::cross(second, third, 1);
        CellResponse response;
        response.m_energy = (first * normal).sum(1) / 6;
        if (p_derivatives)
        {
            // Differentiate the oriented triple product. This also works for a face through the origin.
            response.m_residual =
                at::cat({normal, at::cross(third, first, 1), at::cross(first, second, 1)}, 1) / 6;
            if (!p_tangent)
            {
                return response;
            }
            const auto cross_matrix = [](const Tensor &p_vector) {
                const auto x = p_vector.select(1, 0), y = p_vector.select(1, 1), z = p_vector.select(1, 2);
                const auto zero = at::zeros_like(x);
                return at::stack({zero, -z, y, z, zero, -x, -y, x, zero}, 1).view({-1, 3, 3});
            };
            const auto skew_first = cross_matrix(first), skew_second = cross_matrix(second),
                       skew_third = cross_matrix(third), zero = at::zeros_like(skew_first);
            response.m_tangent = at::cat({at::cat({zero, -skew_third, skew_second}, 2),
                                          at::cat({skew_third, zero, -skew_first}, 2),
                                          at::cat({-skew_second, skew_first, zero}, 2)},
                                         1) /
                                 6;
        }
        return response;
    }
} // namespace torchfea
