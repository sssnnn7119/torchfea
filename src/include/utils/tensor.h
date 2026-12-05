#pragma once
#include "types/coordinates.h"
#include <ATen/ATen.h>
#include <span>
namespace torchfea
{
    using at::Tensor;
    /// Copies contiguous point rows into an owning CPU float64 tensor.
    /// @param[in] p_coordinates Reference or deformed points in mesh order.
    /// @return Tensor of shape [node_count,3].
    Tensor points(std::span<const Point> p_coordinates);
    /// Creates an int64 gather index for a fixed-width batch of mesh cells.
    /// @param[in] p_rows Zero-based vertex indices in cell order.
    /// @return Tensor of shape [cell_count,width].
    template <size_t Width> Tensor connectivity(const std::vector<std::array<int32_t, Width>> &p_rows)
    {
        auto indices =
            at::empty({static_cast<int64_t>(p_rows.size()), static_cast<int64_t>(Width)}, at::kLong);
        auto output = indices.template accessor<int64_t, 2>();
        for (size_t cell = 0; cell < p_rows.size(); ++cell)
        {
            for (size_t corner = 0; corner < Width; ++corner)
            {
                output[cell][corner] = p_rows[cell][corner];
            }
        }
        return indices;
    }
} // namespace torchfea
