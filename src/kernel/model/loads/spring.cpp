#include "model/loads/spring.h"

namespace torchfea
{

    torch::Tensor _spring_tangent_block(const torch::Tensor &p_d, const torch::Tensor &p_k,
                                        const torch::Tensor &p_L0, const double p_eps)
    {
        const auto l = torch::linalg_norm(p_d);
        if (l.item<double>() < p_eps)
        {
            return torch::zeros({3, 3}, p_d.options());
        }
        const auto n = p_d / l;
        const auto I = torch::eye(3, p_d.options());
        const auto K = p_k * (torch::outer(n, n) + ((l - p_L0) / l) * (I - torch::outer(n, n)));
        return K;
    }
} // namespace torchfea
