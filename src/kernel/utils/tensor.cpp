#include "utils/tensor.h"
namespace torchfea
{
    Tensor points(std::span<const Point> p_coordinates)
    {
        auto positions = at::empty({static_cast<int64_t>(p_coordinates.size()), 3}, at::kDouble);
        auto output = positions.accessor<double, 2>();
        for (size_t node = 0; node < p_coordinates.size(); ++node)
        {
            for (size_t axis = 0; axis < 3; ++axis)
            {
                output[node][axis] = p_coordinates[node][axis];
            }
        }
        return positions;
    }
} // namespace torchfea
