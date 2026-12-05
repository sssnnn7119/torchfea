#pragma once
#include "utils/tensor.h"
namespace torchfea
{
    /// Adds one rigid coupling's reference-point residual, cross terms and 6x6 tangent to a COO assembly.
    std::tuple<Tensor, Tensor, Tensor> reduce_couple(const Tensor &p_nodes, const Tensor &p_first,
                                                     const Tensor &p_second, const Tensor &p_residual,
                                                     int64_t p_node_start, int64_t p_rp_start,
                                                     int64_t p_node_count,
                                                     const std::optional<Tensor> &p_indices,
                                                     const std::optional<Tensor> &p_values);
} // namespace torchfea
