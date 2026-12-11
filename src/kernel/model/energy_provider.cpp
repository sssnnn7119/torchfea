#include "model/energy_provider.h"

#include <array>

namespace torchfea
{
    torch::Tensor ForceAndTangent::coo_indices(const torch::Tensor &p_dofs)
    {
        const auto shape = std::array<int64_t, 3>{p_dofs.size(0), p_dofs.size(1), p_dofs.size(1)};
        return torch::stack(
            {p_dofs.unsqueeze(2).expand(shape).flatten(), p_dofs.unsqueeze(1).expand(shape).flatten()});
    }
}  // namespace torchfea
