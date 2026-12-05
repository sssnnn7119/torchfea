#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Returns a deterministic producer-first ordering of named kinematic constraints.
    ///
    /// @param[in] p_names Names.
    /// @param[in] p_reads Reads.
    /// @param[in] p_writes Writes.
    /// @return Deterministic producer-first ordering of named kinematic constraints.
    std::vector<int64_t> constraint_order(const std::vector<std::string> &p_names, at::TensorList p_reads,
                                          at::TensorList p_writes);
} // namespace torchfea
