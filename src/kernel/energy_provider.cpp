#include "energy_provider.h"

#include <limits>

namespace torchfea
{
    std::pair<torch::Tensor, torch::Tensor>
    ForceAndTangent::coo_indices(const std::vector<torch::Tensor> &p_connectivity,
                                 const int64_t p_num_nodes, const int64_t p_offset)
    {
        TORCH_CHECK(!p_connectivity.empty(), "Missing connectivity for tangent assembly.");
        TORCH_CHECK(p_num_nodes > 0 && p_num_nodes <= std::numeric_limits<int64_t>::max() / p_num_nodes,
                    "Invalid node count for tangent assembly.");

        // Map node pairs once, before expanding the nine Cartesian entries of each unique block.
        std::vector<torch::Tensor> keys;
        keys.reserve(p_connectivity.size());
        for (const auto &nodes : p_connectivity)
        {
            keys.push_back((nodes.unsqueeze(2) * p_num_nodes + nodes.unsqueeze(1)).flatten());
        }
        const auto [pairs, inverse, counts] =
            torch::_unique2(keys.size() == 1 ? keys.front() : torch::cat(keys), true, true, false);
        const auto components = torch::arange(9, pairs.options());
        const auto rows = torch::floor_divide(pairs, p_num_nodes) * 3 + p_offset;
        const auto cols = pairs.remainder(p_num_nodes) * 3 + p_offset;
        const auto indices = torch::stack({(rows.unsqueeze(1) + torch::floor_divide(components, 3)).flatten(),
                                           (cols.unsqueeze(1) + components.remainder(3)).flatten()});
        return {indices, inverse};
    }
}  // namespace torchfea
