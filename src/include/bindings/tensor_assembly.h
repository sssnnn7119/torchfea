#pragma once
#include "model/assembly.h"
#include <cstdint>

namespace torchfea
{
    /// Publishes an immutable assembly snapshot for graph-preserving LibTorch calls.
    /// @param[in] p_assembly Assembly to copy while the model lock is held.
    /// @return Process-local identifier owned by the caller until release_tensor_assembly.
    int64_t share_tensor_assembly(const Assembly &p_assembly);
    /// Applies material regions and their parameter tensors from a compatible snapshot.
    void apply_material_snapshot(Assembly &p_assembly, int64_t p_id);
    /// Releases the caller's reference to the registered snapshot.
    /// @param[in] p_id Identifier returned by share_tensor_assembly.
    void release_tensor_assembly(int64_t p_id);
} // namespace torchfea
