#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Runs SciPy cKDTree's reference pair query on contiguous Gaussian midpoints.
    /// @param[in] p_first First midpoint cloud of shape [element, 3].
    /// @param[in] p_second Second midpoint cloud in cross-contact mode.
    /// @param[in] p_radius Maximum Euclidean pair distance.
    /// @param[in] p_self_contact Selects query_pairs instead of sparse_distance_matrix.
    /// @return Pair indices of shape [2, pair_count], in the reference traversal order.
    Tensor query_contact_pairs(const Tensor &p_first, const Tensor &p_second, double p_radius, bool p_self_contact);
} // namespace torchfea
