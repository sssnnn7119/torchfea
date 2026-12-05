#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Returns a deterministic producer-first ordering of named kinematic constraints.
    std::vector<int64_t> constraint_order(const std::vector<std::string> &p_names, at::TensorList p_reads,
                                          at::TensorList p_writes);
} // namespace torchfea
